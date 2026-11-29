"""Ingestion-пайплайн: backfill / incremental / reindex.

Путь одного документа:
  MinIO(bronze) -> parse -> chunk -> embed -> upsert(Qdrant) ->
  upsert(chunk_index + FTS) -> артефакт(silver) -> метрики.

Идемпотентность: если chunk_index уже содержит чанки этой (doc_id, version),
документ пропускается; эмбеддинги при этом берутся из кэша Redis.

CLI:
  python -m ragpipe.ingest --mode backfill|incremental|reindex \
      [--wait-for-deps] [--seed-if-empty] [--doc-id N]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import db, storage, vectorstore, lexical
from .config import settings
from .common import (
    get_logger,
    Hit,
    chunk_id_of,
    sha256_hex,
    record_metrics,
)
from .parsing import parse_document, ParseError
from .chunking import chunk_document
from .embeddings import embed_texts

logger = get_logger(__name__)

_SUFFIX_MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown",
    ".txt": "text/plain",
}


# --------------------------------------------------------------------------- #
# Загрузка актуальных документов
# --------------------------------------------------------------------------- #
def load_current_docs(doc_id: int | None = None) -> list[dict[str, Any]]:
    """Актуальные документы: сначала dim_document, при пустоте — из источника."""
    rows = db.fetch_all(
        "SELECT doc_id, version, title, doc_type, department, acl_group, status, "
        "checksum, object_key, effective_from FROM public.dim_document "
        "WHERE is_current" + (" AND doc_id = %s" if doc_id else "") + " ORDER BY doc_id",
        (doc_id,) if doc_id else None,
    )
    if rows:
        return [_meta_from_dim(r) for r in rows]

    # fallback: dim_document пуст (Debezium ещё не отработал) — читаем источник
    logger.info("dim_document пуст — беру актуальные версии из public.documents")
    src_rows = db.fetch_all(
        """
        SELECT d.doc_id, v.version, d.title, d.doc_type, d.department, d.acl_group,
               d.status, v.checksum, v.object_key, d.effective_from
        FROM public.documents d
        JOIN public.document_versions v
             ON v.doc_id = d.doc_id AND v.is_current
        WHERE d.status = 'published'
        """ + (" AND d.doc_id = %s" if doc_id else "") + " ORDER BY d.doc_id",
        (doc_id,) if doc_id else None,
    )
    return [_meta_from_src(r) for r in src_rows]


def _meta_from_dim(row: dict[str, Any]) -> dict[str, Any]:
    """Нормализовать строку dim_document в meta-словарь."""
    eff = row.get("effective_from")
    return {
        "doc_id": int(row["doc_id"]),
        "version": int(row.get("version") or 1),
        "title": row.get("title") or "",
        "doc_type": row.get("doc_type") or "",
        "department": row.get("department") or "",
        "acl_group": row.get("acl_group") or "",
        "status": row.get("status") or "published",
        "checksum": row.get("checksum") or "",
        "object_key": row.get("object_key") or "",
        "effective_from": _iso(eff),
    }


def _meta_from_src(row: dict[str, Any]) -> dict[str, Any]:
    """Нормализовать строку источника в meta-словарь."""
    return {
        "doc_id": int(row["doc_id"]),
        "version": int(row.get("version") or 1),
        "title": row.get("title") or "",
        "doc_type": row.get("doc_type") or "",
        "department": row.get("department") or "",
        "acl_group": row.get("acl_group") or "",
        "status": row.get("status") or "published",
        "checksum": row.get("checksum") or "",
        "object_key": row.get("object_key") or "",
        "effective_from": _iso(row.get("effective_from")),
    }


def _iso(value: Any) -> str:
    """Привести дату/время к ISO-строке."""
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


# --------------------------------------------------------------------------- #
# Аудит
# --------------------------------------------------------------------------- #
def _start_run(mode: str) -> int:
    """Создать запись ingest_run (status='running')."""
    with db.connection() as conn:
        row = conn.execute(
            "INSERT INTO public.ingest_run (mode, status) VALUES (%s, 'running') RETURNING run_id",
            (mode,),
        ).fetchone()
    return int(row["run_id"])


def _finish_run(run_id: int, counts: dict[str, int], status: str) -> None:
    """Обновить запись ingest_run по завершении."""
    with db.connection() as conn:
        conn.execute(
            """
            UPDATE public.ingest_run
               SET finished_at = now(), docs_total = %s, docs_ok = %s, docs_failed = %s,
                   docs_skipped = %s, chunks = %s, status = %s
             WHERE run_id = %s
            """,
            (counts["docs_total"], counts["docs_ok"], counts["docs_failed"],
             counts["docs_skipped"], counts["chunks"], status, run_id),
        )


def _log_error(run_id: int | None, doc_id: int | None, stage: str, error: str) -> None:
    """Записать ошибку этапа в ingest_error."""
    try:
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO public.ingest_error (run_id, doc_id, stage, error) "
                "VALUES (%s, %s, %s, %s)",
                (run_id, doc_id, stage, error[:2000]),
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Не удалось записать ingest_error: %s", exc)


# --------------------------------------------------------------------------- #
# Индексация одного документа
# --------------------------------------------------------------------------- #
def _already_indexed(doc_id: int, version: int) -> bool:
    """Индексировался ли уже этот (doc_id, version)."""
    row = db.fetch_one(
        "SELECT 1 AS ok FROM public.chunk_index WHERE doc_id = %s AND version = %s LIMIT 1",
        (doc_id, version),
    )
    return row is not None


def _index_document(meta: dict[str, Any], run_id: int | None = None) -> int:
    """Проиндексировать документ. Возвращает число чанков.

    Бросает исключения этапов — вызывающий код их классифицирует.
    """
    doc_id = meta["doc_id"]
    version = meta["version"]
    object_key = meta["object_key"]

    # 1) Скачать исходник из bronze
    try:
        data = storage.get_object(settings.bucket_bronze, object_key)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"download:{exc}") from exc

    # 2) Распарсить
    suffix = Path(object_key).suffix.lower() or ".bin"
    mime = _SUFFIX_MIME.get(suffix)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            parsed = parse_document(Path(tmp.name), mime)
        except ParseError as exc:
            raise RuntimeError(f"parse:{exc}") from exc

    if parsed.is_empty():
        logger.warning("Документ doc_id=%s v%s: пустой текст (возможно, скан без OCR)",
                       doc_id, version)

    # 3) Чанкинг
    chunks = chunk_document(
        parsed.text,
        parsed.page_map,
        meta,
        target_tokens=settings.chunk_target_tokens,
        overlap=settings.chunk_overlap,
        min_tokens=settings.chunk_min_tokens,
        chars_per_token=settings.chars_per_token,
    )
    if not chunks:
        logger.warning("Документ doc_id=%s v%s: чанков не получилось", doc_id, version)
        return 0

    # 4) Эмбеддинги
    vectors = embed_texts([c.text for c in chunks], kind="passage")

    # 5) Сформировать хиты
    hits: list[Hit] = []
    for ch in chunks:
        hits.append(
            Hit(
                chunk_id=chunk_id_of(doc_id, version, ch.chunk_no),
                doc_id=doc_id,
                version=version,
                chunk_no=ch.chunk_no,
                title=meta["title"],
                section=ch.section,
                page=ch.page,
                acl_group=meta["acl_group"],
                doc_type=meta["doc_type"],
                effective_from=meta["effective_from"],
                text=ch.text,
                checksum=sha256_hex(ch.text),
            )
        )

    # 6) Запись в Qdrant.
    #    Перед записью удаляем чанки прежних версий документа: поисковые индексы
    #    хранят только актуальную версию (история версий живёт в dim_document/Silver).
    vectorstore.delete_document(doc_id)
    lexical.delete_document(doc_id)
    with db.connection() as conn:
        conn.execute(
            "DELETE FROM public.chunk_index WHERE doc_id = %s AND version <> %s",
            (doc_id, version),
        )
    try:
        vectorstore.upsert_chunks(hits, vectors)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"index:{exc}") from exc

    # 7) Запись метаданных + FTS в chunk_index
    with db.connection() as conn:
        for hit in hits:
            conn.execute(
                """
                INSERT INTO public.chunk_index
                    (chunk_id, doc_id, version, chunk_no, title, section, page, acl_group,
                     effective_from, n_tokens, checksum, content, indexed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::timestamptz, %s, %s, %s, now())
                ON CONFLICT (chunk_id) DO UPDATE
                    SET content = EXCLUDED.content, checksum = EXCLUDED.checksum,
                        n_tokens = EXCLUDED.n_tokens, section = EXCLUDED.section,
                        page = EXCLUDED.page, effective_from = EXCLUDED.effective_from,
                        indexed_at = now()
                """,
                (hit.chunk_id, doc_id, version, hit.chunk_no, hit.title, hit.section,
                 hit.page, hit.acl_group, hit.effective_from,
                 int(len(hit.text) / settings.chars_per_token), hit.checksum, hit.text),
            )

    # 8) OpenSearch (если активен)
    try:
        lexical.index_chunks(hits)
    except Exception as exc:  # noqa: BLE001
        logger.warning("OpenSearch-индексация не удалась: %s", exc)

    # 9) Артефакт silver
    try:
        _write_silver(doc_id, version, hits)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Не удалось записать silver JSONL: %s", exc)

    return len(hits)


def _write_silver(doc_id: int, version: int, hits: list[Hit]) -> None:
    """Записать JSONL с чанками в silver."""
    lines = [
        json.dumps(
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "version": h.version,
                "chunk_no": h.chunk_no,
                "title": h.title,
                "section": h.section,
                "page": h.page,
                "acl_group": h.acl_group,
                "doc_type": h.doc_type,
                "effective_from": h.effective_from,
                "n_tokens": int(len(h.text) / settings.chars_per_token),
                "checksum": h.checksum,
                "text": h.text,
            },
            ensure_ascii=False,
        )
        for h in hits
    ]
    payload = ("\n".join(lines)).encode("utf-8")
    storage.put_object(
        settings.bucket_silver, storage.silver_key(doc_id, version), payload,
        content_type="application/x-ndjson",
    )


def _classify_error(exc: Exception) -> str:
    """Определить этап ошибки по префиксу сообщения."""
    msg = str(exc)
    for stage in ("download", "parse", "chunk", "embed", "index"):
        if msg.startswith(stage + ":"):
            return stage
    return "index"


# --------------------------------------------------------------------------- #
# Реиндексация / удаление
# --------------------------------------------------------------------------- #
def reindex_one(doc_id: int, version: int) -> int:
    """Полная переиндексация одной версии: удалить старое и проиндексировать заново."""
    logger.info("reindex_one: doc_id=%s v%s", doc_id, version)
    vectorstore.delete_document(doc_id, version)
    lexical.delete_document(doc_id, version)
    with db.connection() as conn:
        conn.execute(
            "DELETE FROM public.chunk_index WHERE doc_id = %s AND version = %s",
            (doc_id, version),
        )

    meta = _load_meta(doc_id, version)
    if meta is None:
        logger.warning("reindex_one: нет актуальной версии doc_id=%s v%s", doc_id, version)
        return 0
    try:
        return _index_document(meta)
    except Exception as exc:  # noqa: BLE001
        stage = _classify_error(exc)
        _log_error(None, doc_id, stage, str(exc))
        logger.error("reindex_one не удался doc_id=%s v%s: %s", doc_id, version, exc)
        return 0


def _load_meta(doc_id: int, version: int) -> dict[str, Any] | None:
    """Метаданные конкретной версии из dim_document (либо источника)."""
    row = db.fetch_one(
        "SELECT doc_id, version, title, doc_type, department, acl_group, status, checksum, "
        "object_key, effective_from FROM public.dim_document "
        "WHERE doc_id = %s AND version = %s ORDER BY effective_from DESC LIMIT 1",
        (doc_id, version),
    )
    if row:
        return _meta_from_dim(row)
    src = db.fetch_one(
        """
        SELECT d.doc_id, v.version, d.title, d.doc_type, d.department, d.acl_group,
               d.status, v.checksum, v.object_key, d.effective_from
        FROM public.documents d
        JOIN public.document_versions v ON v.doc_id = d.doc_id AND v.version = %s
        WHERE d.doc_id = %s
        """,
        (version, doc_id),
    )
    return _meta_from_src(src) if src else None


def remove_one(doc_id: int) -> None:
    """Удалить документ из всех индексов (при delete-событии)."""
    logger.info("remove_one: doc_id=%s", doc_id)
    vectorstore.delete_document(doc_id)
    lexical.delete_document(doc_id)
    with db.connection() as conn:
        conn.execute("DELETE FROM public.chunk_index WHERE doc_id = %s", (doc_id,))


# --------------------------------------------------------------------------- #
# Прогоны
# --------------------------------------------------------------------------- #
def _run_bulk(mode: str, doc_id: int | None = None) -> dict[str, Any]:
    """Batch-прогон по актуальным документам (backfill / incremental)."""
    run_id = _start_run(mode)
    started = time.perf_counter()
    docs = load_current_docs(doc_id)

    counts = {"docs_total": len(docs), "docs_ok": 0, "docs_failed": 0,
              "docs_skipped": 0, "chunks": 0}
    newest_dt: datetime | None = None

    for meta in docs:
        did, ver = meta["doc_id"], meta["version"]
        try:
            if _already_indexed(did, ver):
                counts["docs_skipped"] += 1
                logger.info("Пропуск (уже проиндексирован): doc_id=%s v%s", did, ver)
            else:
                n = _index_document(meta, run_id)
                counts["docs_ok"] += 1
                counts["chunks"] += n
                logger.info("Проиндексирован doc_id=%s v%s: %d чанков", did, ver, n)
            dt = _parse_dt(meta["effective_from"])
            if dt and (newest_dt is None or dt > newest_dt):
                newest_dt = dt
        except Exception as exc:  # noqa: BLE001
            counts["docs_failed"] += 1
            stage = _classify_error(exc)
            _log_error(run_id, did, stage, str(exc))
            logger.error("Ошибка индексации doc_id=%s v%s: %s", did, ver, exc)

    duration = time.perf_counter() - started
    status = "ok" if counts["docs_failed"] == 0 else "partial"
    _finish_run(run_id, counts, status)

    freshness = (datetime.now(timezone.utc) - newest_dt).total_seconds() if newest_dt else 0.0

    with db.connection() as conn:
        record_metrics(conn, [
            ("docs_total", counts["docs_total"], {"mode": mode}),
            ("docs_ok", counts["docs_ok"], {"mode": mode}),
            ("docs_skipped", counts["docs_skipped"], {"mode": mode}),
            ("docs_failed", counts["docs_failed"], {"mode": mode}),
            ("chunks", counts["chunks"], {"mode": mode}),
            ("duration_sec", duration, {"mode": mode}),
            ("freshness_lag_sec", freshness, {"mode": mode}),
        ])

    summary = {**counts, "mode": mode, "run_id": run_id,
               "duration_sec": round(duration, 3), "status": status}
    logger.info("Прогон %s завершён: %s", mode, summary)
    return summary


def _run_reindex() -> dict[str, Any]:
    """Разобрать очередь reindex_queue (status='pending')."""
    run_id = _start_run("reindex")
    started = time.perf_counter()
    pending = db.fetch_all(
        "SELECT id, doc_id, version FROM public.reindex_queue "
        "WHERE status = 'pending' ORDER BY id"
    )

    counts = {"docs_total": len(pending), "docs_ok": 0, "docs_failed": 0,
              "docs_skipped": 0, "chunks": 0}

    for item in pending:
        qid, doc_id, version = int(item["id"]), int(item["doc_id"]), int(item["version"])
        try:
            n = reindex_one(doc_id, version)
            counts["chunks"] += n
            counts["docs_ok"] += 1
            _mark_queue(qid, "done")
        except Exception as exc:  # noqa: BLE001
            counts["docs_failed"] += 1
            _log_error(run_id, doc_id, _classify_error(exc), str(exc))
            _mark_queue(qid, "failed")

    duration = time.perf_counter() - started
    status = "ok" if counts["docs_failed"] == 0 else "partial"
    _finish_run(run_id, counts, status)

    with db.connection() as conn:
        record_metrics(conn, [
            ("docs_total", counts["docs_total"], {"mode": "reindex"}),
            ("docs_ok", counts["docs_ok"], {"mode": "reindex"}),
            ("docs_failed", counts["docs_failed"], {"mode": "reindex"}),
            ("chunks", counts["chunks"], {"mode": "reindex"}),
            ("duration_sec", duration, {"mode": "reindex"}),
        ])

    summary = {**counts, "mode": "reindex", "run_id": run_id,
               "duration_sec": round(duration, 3), "status": status}
    logger.info("Reindex завершён: %s", summary)
    return summary


def _mark_queue(qid: int, status: str) -> None:
    """Пометить задачу очереди как done/failed."""
    with db.connection() as conn:
        conn.execute(
            "UPDATE public.reindex_queue SET status = %s, processed_at = now() WHERE id = %s",
            (status, qid),
        )


def _parse_dt(value: Any) -> datetime | None:
    """Разобрать ISO-строку/date в aware-datetime (или None)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        s = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


# --------------------------------------------------------------------------- #
# Оркестрация
# --------------------------------------------------------------------------- #
def run_pipeline(
    mode: str,
    wait_for_deps: bool = False,
    seed_if_empty: bool | None = None,
    doc_id: int | None = None,
) -> dict[str, Any]:
    """Запустить пайплайн в указанном режиме и вернуть сводку."""
    if wait_for_deps:
        db.wait_for_postgres(180)
        storage.wait_for_minio(180)
        vectorstore.wait_ready(180)

    storage.ensure_buckets()
    vectorstore.ensure_collection()
    lexical.ensure_index()

    if mode == "backfill":
        do_seed = True if seed_if_empty is None else seed_if_empty
        if do_seed:
            from . import seed

            cnt = db.fetch_one("SELECT count(*) AS n FROM public.documents")
            if not cnt or int(cnt["n"]) == 0:
                logger.info("Источник пуст — засеиваю демо-корпус")
                seed.seed_corpus()

    if mode == "reindex":
        return _run_reindex()
    if mode in ("backfill", "incremental"):
        return _run_bulk(mode, doc_id)
    raise ValueError(f"Неизвестный режим: {mode}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="RAG ingestion pipeline")
    parser.add_argument("--mode", choices=["backfill", "incremental", "reindex"],
                        default="backfill")
    parser.add_argument("--wait-for-deps", action="store_true",
                        help="ждать готовности PostgreSQL/MinIO/Qdrant")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed-if-empty", dest="seed_if_empty", action="store_true",
                            default=None, help="засеять демо-корпус, если источник пуст")
    seed_group.add_argument("--no-seed", dest="seed_if_empty", action="store_false",
                            default=None, help="не засеивать корпус")
    parser.add_argument("--doc-id", type=int, default=None, help="обработать один документ")
    args = parser.parse_args(argv)

    summary = run_pipeline(
        args.mode,
        wait_for_deps=args.wait_for_deps,
        seed_if_empty=args.seed_if_empty,
        doc_id=args.doc_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
