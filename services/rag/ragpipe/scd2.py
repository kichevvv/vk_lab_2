"""SCD Type 2: применение CDC-событий из топика dms.public.documents к dim_document.

Событие — плоский JSON строки таблицы + служебные поля:
  * __op          — операция: c (create) / u (update) / d (delete) / r (snapshot read)
  * __source_ts_ms — event-time в миллисекундах (из Debezium source.ts_ms)
  * __deleted     — при delete.handling.mode=rewrite

Логика (Type 2):
  1) delete -> закрыть актуальную запись (effective_to=event_time, is_current=FALSE);
  2) идемпотентность: (doc_id, version, checksum) уже есть -> noop;
  3) иначе закрыть актуальную и вставить новую (is_current=TRUE);
  4) транзакционно; конфликт уникальных индексов -> noop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone

from . import db
from .common import get_logger, sha256_hex

logger = get_logger(__name__)


@dataclass
class SCD2Result:
    """Результат применения одного CDC-события."""

    action: str            # created | updated | deleted | noop
    doc_id: int | None = None
    version: int | None = None
    checksum: str | None = None


def _op(payload: dict) -> str:
    """Определить операцию события (учитывая __deleted)."""
    if str(payload.get("__deleted", "")).lower() in ("true", "1"):
        return "d"
    return str(payload.get("__op") or payload.get("op") or "u").lower()


def _event_time(payload: dict) -> datetime:
    """Время события из __source_ts_ms (fallback — now())."""
    ts_ms = payload.get("__source_ts_ms") or payload.get("source_ts_ms")
    if ts_ms is not None:
        try:
            return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc)
        except (TypeError, ValueError, OSError):
            pass
    return datetime.now(timezone.utc)


def _checksum(payload: dict) -> str:
    """Checksum события: из payload либо синтетический от object_key/версии."""
    checksum = payload.get("checksum")
    if checksum:
        return str(checksum)
    key = payload.get("object_key") or ""
    return sha256_hex(f"{payload.get('doc_id')}|{key}")


def apply_change(payload: dict) -> SCD2Result:
    """Применить одно CDC-событие к dim_document (SCD Type 2)."""
    if "doc_id" not in payload:
        logger.warning("CDC-событие без doc_id, пропуск: %s", list(payload.keys()))
        return SCD2Result(action="noop")

    doc_id = int(payload["doc_id"])
    op = _op(payload)
    event_time = _event_time(payload)

    # --- Удаление ---
    if op == "d":
        with db.connection() as conn:
            conn.execute(
                "UPDATE public.dim_document SET effective_to = %s, is_current = FALSE "
                "WHERE doc_id = %s AND is_current",
                (event_time, doc_id),
            )
        logger.info("SCD2 delete: doc_id=%s закрыт на %s", doc_id, event_time)
        return SCD2Result(action="deleted", doc_id=doc_id)

    version = int(payload.get("version") or payload.get("current_version") or 1)
    checksum = _checksum(payload)

    with db.connection() as conn:
        # --- Идемпотентность ---
        exists = conn.execute(
            "SELECT 1 FROM public.dim_document "
            "WHERE doc_id = %s AND version = %s AND checksum = %s",
            (doc_id, version, checksum),
        ).fetchone()
        if exists:
            return SCD2Result(action="noop", doc_id=doc_id, version=version, checksum=checksum)

        # Есть ли актуальная запись (для определения created/updated)
        prev = conn.execute(
            "SELECT checksum FROM public.dim_document WHERE doc_id = %s AND is_current",
            (doc_id,),
        ).fetchone()
        action = "updated" if prev else "created"

        # Закрыть актуальную версию
        conn.execute(
            "UPDATE public.dim_document SET effective_to = %s, is_current = FALSE "
            "WHERE doc_id = %s AND is_current",
            (event_time, doc_id),
        )

        # Вставить новую актуальную версию (гонку гасим ON CONFLICT DO NOTHING)
        cur = conn.execute(
            """
            INSERT INTO public.dim_document
                (doc_id, version, title, doc_type, department, acl_group, status,
                 checksum, object_key, effective_from, effective_to, is_current, source_ts)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL, TRUE, %s)
            ON CONFLICT DO NOTHING
            """,
            (
                doc_id,
                version,
                str(payload.get("title") or ""),
                str(payload.get("doc_type") or ""),
                str(payload.get("department") or ""),
                str(payload.get("acl_group") or ""),
                str(payload.get("status") or "published"),
                checksum,
                str(payload.get("object_key") or ""),
                event_time,
                event_time,
            ),
        )
        if cur.rowcount == 0:
            logger.info("SCD2 noop (конфликт уникальности): doc_id=%s v%s", doc_id, version)
            return SCD2Result(action="noop", doc_id=doc_id, version=version, checksum=checksum)

    logger.info("SCD2 %s: doc_id=%s v%s checksum=%s", action, doc_id, version, checksum[:8])
    return SCD2Result(action=action, doc_id=doc_id, version=version, checksum=checksum)


def enqueue_reindex(
    doc_id: int,
    version: int,
    reason: str,
    payload: dict | None = None,
) -> int:
    """Поставить задачу переиндексации в reindex_queue (status='pending')."""
    with db.connection() as conn:
        cur = conn.execute(
            "INSERT INTO public.reindex_queue (doc_id, version, reason, payload, status) "
            "VALUES (%s, %s, %s, %s::jsonb, 'pending') RETURNING id",
            (
                int(doc_id),
                int(version),
                str(reason),
                json.dumps(payload or {}, ensure_ascii=False, default=str),
            ),
        )
        row = cur.fetchone()
    return int(row["id"]) if row else 0


def current_documents() -> list[dict]:
    """Актуальные версии документов из dim_document."""
    return db.fetch_all(
        "SELECT * FROM public.dim_document WHERE is_current ORDER BY doc_id"
    )
