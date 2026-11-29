"""FastAPI-приложение RAG-сервиса.

Эндпоинты:
  GET  /health                       — статусы зависимостей и настройки бэкендов
  POST /search                       — гибридный поиск со всеми скорами
  POST /answer                       — ответ с цитатами
  POST /feedback                     — обратная связь пользователя
  GET  /documents                    — актуальные документы (dim_document)
  GET  /documents/{doc_id}/history   — история версий (демонстрация SCD2)
  POST /admin/ingest                 — запуск пайплайна (backfill|reindex)
  POST /eval/run                     — оценка качества поиска
  GET  /metrics                       — метрики Prometheus
  GET  /                               — краткая справка
"""

from __future__ import annotations

import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from . import db, storage, vectorstore, lexical, generation
from .config import settings
from .common import get_logger
from .retrieval import hybrid_search
from . import ingest as ingest_mod
from . import eval as eval_mod
from . import rerank as rerank_mod

logger = get_logger(__name__)

app = FastAPI(title="RAG Doc Search", version="1.0.0")

# --------------------------------------------------------------------------- #
# Метрики Prometheus
# --------------------------------------------------------------------------- #
REQUEST_COUNT = Counter("rag_requests_total", "Число запросов к API", ["endpoint", "status"])
REQUEST_LATENCY = Histogram("rag_request_latency_seconds", "Латентность запросов", ["endpoint"])
NO_ANSWER = Counter("rag_no_answer_total", "Число ответов «не нашёл»")

# Защита от параллельного запуска пайплайна
_INGEST_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Модели запросов
# --------------------------------------------------------------------------- #
class SearchRequest(BaseModel):
    """Тело POST /search."""

    query: str
    k: int = 5
    acl_groups: list[str] | None = None
    as_of: str | None = None
    doc_types: list[str] | None = None


class AnswerRequest(BaseModel):
    """Тело POST /answer."""

    query: str
    k: int = 5
    acl_groups: list[str] | None = None
    as_of: str | None = None


class FeedbackRequest(BaseModel):
    """Тело POST /feedback."""

    query: str
    answer: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    rating: int | None = None
    no_answer: bool = False
    user_id: str | None = None


class IngestRequest(BaseModel):
    """Тело POST /admin/ingest."""

    mode: str = "backfill"


class EvalRequest(BaseModel):
    """Тело POST /eval/run."""

    retriever: str = "hybrid_rerank"
    k: int = 5


# --------------------------------------------------------------------------- #
# /health
# --------------------------------------------------------------------------- #
def _redis_ok() -> bool:
    """Проверка Redis."""
    try:
        import redis

        client = redis.from_url(settings.redis_url, socket_connect_timeout=3)
        client.ping()
        return True
    except Exception:  # noqa: BLE001
        return False


@app.get("/health")
def health() -> dict[str, Any]:
    """Статусы зависимостей (ok|degraded|down) и текущие настройки бэкендов."""
    checks = {
        "postgres": db.ping(),
        "qdrant": vectorstore.ping(),
        "minio": storage.ping(),
        "redis": _redis_ok(),
        "opensearch": lexical._opensearch_available() if settings.lexical_backend == "opensearch" else False,
        "tei": rerank_mod.is_available() if settings.embedding_backend == "tei" else False,
        "ollama": generation.ollama_available(),
    }
    services = {name: ("ok" if ok else "down") for name, ok in checks.items()}

    # Ядро: postgres + qdrant + minio. Остальное — опционально.
    core_ok = checks["postgres"] and checks["qdrant"] and checks["minio"]
    status = "ok" if core_ok else "degraded"
    return {
        "status": status,
        "version": app.version,
        "services": services,
        "settings": settings.backends(),
    }


# --------------------------------------------------------------------------- #
# /search, /answer, /feedback
# --------------------------------------------------------------------------- #
@app.post("/search")
def search(req: SearchRequest) -> dict[str, Any]:
    """Гибридный поиск с раздельными скорами по каналам и таймингами."""
    start = time.perf_counter()
    try:
        result = hybrid_search(
            req.query, k=req.k, acl_groups=req.acl_groups, as_of=req.as_of,
            doc_types=req.doc_types,
        )
    except Exception as exc:  # noqa: BLE001
        REQUEST_COUNT.labels(endpoint="/search", status="error").inc()
        logger.exception("Ошибка поиска: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        REQUEST_LATENCY.labels(endpoint="/search").observe(time.perf_counter() - start)

    REQUEST_COUNT.labels(endpoint="/search", status="ok").inc()
    if not result.hits:
        NO_ANSWER.inc()
    return {
        "query": req.query,
        "count": len(result.hits),
        "hits": [h.to_dict() for h in result.hits],
        "timings": result.timings,
    }


@app.post("/answer")
def answer(req: AnswerRequest) -> dict[str, Any]:
    """Ответ с цитатами; no_answer=true, если хитов не нашлось."""
    start = time.perf_counter()
    try:
        result = hybrid_search(req.query, k=req.k, acl_groups=req.acl_groups, as_of=req.as_of)
        gen = generation.answer(req.query, result.hits)
    except Exception as exc:  # noqa: BLE001
        REQUEST_COUNT.labels(endpoint="/answer", status="error").inc()
        logger.exception("Ошибка генерации ответа: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        REQUEST_LATENCY.labels(endpoint="/answer").observe(time.perf_counter() - start)

    REQUEST_COUNT.labels(endpoint="/answer", status="ok").inc()
    if gen.get("no_answer"):
        NO_ANSWER.inc()
    return {
        "query": req.query,
        "answer": gen["answer"],
        "mode": gen["mode"],
        "citations": gen["citations"],
        "no_answer": gen["no_answer"],
        "hits": [h.to_dict() for h in result.hits],
        "timings": result.timings,
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict[str, Any]:
    """Сохранить обратную связь пользователя."""
    try:
        with db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO public.feedback
                    (query, answer, chunk_ids, rating, no_answer, user_id)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING id
                """,
                (req.query, req.answer, req.chunk_ids, req.rating,
                 req.no_answer, req.user_id),
            ).fetchone()
    except Exception as exc:  # noqa: BLE001
        REQUEST_COUNT.labels(endpoint="/feedback", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    REQUEST_COUNT.labels(endpoint="/feedback", status="ok").inc()
    return {"ok": True, "feedback_id": int(row["id"]) if row else None}


# --------------------------------------------------------------------------- #
# /documents
# --------------------------------------------------------------------------- #
@app.get("/documents")
def documents() -> dict[str, Any]:
    """Актуальные строки dim_document."""
    rows = db.fetch_all(
        "SELECT doc_id, version, title, doc_type, department, acl_group, status, "
        "checksum, effective_from, effective_to, is_current FROM public.dim_document "
        "WHERE is_current ORDER BY doc_id"
    )
    return {"count": len(rows), "documents": [_jsonable(r) for r in rows]}


@app.get("/documents/{doc_id}/history")
def document_history(doc_id: int) -> dict[str, Any]:
    """Все версии документа из dim_document (демонстрация работы SCD2)."""
    rows = db.fetch_all(
        "SELECT doc_id, version, title, checksum, effective_from, effective_to, is_current "
        "FROM public.dim_document WHERE doc_id = %s ORDER BY effective_from",
        (doc_id,),
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Документ не найден в dim_document")
    return {"doc_id": doc_id, "versions": [_jsonable(r) for r in rows]}


# --------------------------------------------------------------------------- #
# /admin/ingest
# --------------------------------------------------------------------------- #
@app.post("/admin/ingest")
def admin_ingest(req: IngestRequest) -> dict[str, Any]:
    """Запустить пайплайн (блокирующе, с защитой от параллельного запуска)."""
    if req.mode not in ("backfill", "reindex", "incremental"):
        raise HTTPException(status_code=400, detail="mode должен быть backfill|reindex|incremental")
    if not _INGEST_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Пайплайн уже выполняется")
    try:
        summary = ingest_mod.run_pipeline(req.mode, seed_if_empty=(req.mode == "backfill"))
    except Exception as exc:  # noqa: BLE001
        REQUEST_COUNT.labels(endpoint="/admin/ingest", status="error").inc()
        logger.exception("Ошибка пайплайна: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _INGEST_LOCK.release()

    REQUEST_COUNT.labels(endpoint="/admin/ingest", status="ok").inc()
    return summary


# --------------------------------------------------------------------------- #
# /eval/run
# --------------------------------------------------------------------------- #
@app.post("/eval/run")
def eval_run(req: EvalRequest) -> dict[str, Any]:
    """Прогнать оценку одного ретривера и записать метрики в eval_result."""
    if req.retriever not in eval_mod.RETRIEVERS:
        raise HTTPException(status_code=400, detail=f"retriever ∈ {eval_mod.RETRIEVERS}")
    try:
        results = eval_mod.run_eval(k=req.k, retrievers=[req.retriever])
    except Exception as exc:  # noqa: BLE001
        REQUEST_COUNT.labels(endpoint="/eval/run", status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    REQUEST_COUNT.labels(endpoint="/eval/run", status="ok").inc()
    return {"results": results}


# --------------------------------------------------------------------------- #
# /metrics, /
# --------------------------------------------------------------------------- #
@app.get("/metrics")
def metrics() -> PlainTextResponse:
    """Метрики Prometheus."""
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/")
def root() -> dict[str, Any]:
    """Краткая справка по эндпоинтам."""
    return {
        "service": "RAG Doc Search",
        "version": app.version,
        "settings": settings.backends(),
        "endpoints": {
            "GET /health": "статусы зависимостей и настройки",
            "POST /search": "гибридный поиск {query, k, acl_groups, as_of, doc_types}",
            "POST /answer": "ответ с цитатами {query, k, acl_groups, as_of}",
            "POST /feedback": "обратная связь {query, answer, chunk_ids, rating, no_answer, user_id}",
            "GET /documents": "актуальные документы (dim_document)",
            "GET /documents/{doc_id}/history": "история версий (SCD2)",
            "POST /admin/ingest": "запуск пайплайна {mode}",
            "POST /eval/run": "оценка поиска {retriever, k}",
            "GET /metrics": "метрики Prometheus",
        },
    }


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    """Привести строку БД к JSON-совместимому виду."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if hasattr(value, "isoformat"):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out
