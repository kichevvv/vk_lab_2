"""Векторное хранилище Qdrant: коллекция reg_chunks, HNSW, payload-фильтры.

Точка соответствует чанку; id — детерминированный UUID5 от
'{doc_id}|{version}|{chunk_no}', что делает upsert идемпотентным.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    HnswConfigDiff,
    PayloadSchemaType,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    Range,
    FilterSelector,
)

from .config import settings
from .common import get_logger, Hit, point_id_of

logger = get_logger(__name__)

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    """Ленивый singleton-клиент Qdrant."""
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url, timeout=30.0)
    return _client


# --------------------------------------------------------------------------- #
# Схема коллекции
# --------------------------------------------------------------------------- #
def ensure_collection() -> None:
    """Создать коллекцию и payload-индексы, если их ещё нет."""
    client = get_client()
    name = settings.qdrant_collection
    try:
        existing = {c.name for c in client.get_collections().collections}
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Qdrant недоступен: {exc}") from exc

    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
            hnsw_config=HnswConfigDiff(m=16, ef_construct=200, on_disk=False),
        )
        logger.info("Коллекция Qdrant '%s' создана", name)
    else:
        logger.info("Коллекция Qdrant '%s' уже существует", name)

    indexes = {
        "doc_id": PayloadSchemaType.INTEGER,
        "version": PayloadSchemaType.INTEGER,
        "acl_group": PayloadSchemaType.KEYWORD,
        "doc_type": PayloadSchemaType.KEYWORD,
        "is_current": PayloadSchemaType.BOOL,
        "effective_from_ts": PayloadSchemaType.INTEGER,
    }
    for field, schema in indexes.items():
        try:
            client.create_payload_index(
                collection_name=name, field_name=field, field_schema=schema,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("payload-индекс %s: %s", field, exc)


def wait_ready(timeout: int = 180, poll: float = 2.0) -> bool:
    """Дождаться готовности Qdrant (с таймаутом)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            get_client().get_collections()
            logger.info("Qdrant готов")
            return True
        except Exception:  # noqa: BLE001
            time.sleep(poll)
    logger.error("Qdrant не поднялся за %s c", timeout)
    return False


# --------------------------------------------------------------------------- #
# Запись
# --------------------------------------------------------------------------- #
def upsert_chunks(hits: list[Hit], vectors: list[list[float]]) -> int:
    """Записать/обновить точки чанков в Qdrant. Возвращает число точек."""
    if not hits:
        return 0
    if len(hits) != len(vectors):
        raise ValueError("Число хитов и векторов не совпадает")

    points: list[PointStruct] = []
    for hit, vector in zip(hits, vectors):
        points.append(
            PointStruct(
                id=point_id_of(hit.doc_id, hit.version, hit.chunk_no),
                vector=vector,
                payload=_build_payload(hit),
            )
        )

    get_client().upsert(collection_name=settings.qdrant_collection, points=points)
    logger.debug("Qdrant upsert: %d точек", len(points))
    return len(points)


def _build_payload(hit: Hit) -> dict[str, Any]:
    """Payload точки Qdrant по контракту + служебные поля для фильтров."""
    return {
        "chunk_id": hit.chunk_id,
        "doc_id": int(hit.doc_id),
        "version": int(hit.version),
        "chunk_no": int(hit.chunk_no),
        "title": hit.title,
        "section": hit.section,
        "page": hit.page,
        "acl_group": hit.acl_group,
        "doc_type": hit.doc_type,
        "effective_from": hit.effective_from,
        "text": (hit.text or "")[:2000],
        "checksum": hit.checksum,
        # Служебные поля для payload-фильтров
        "is_current": True,
        "effective_from_ts": _iso_to_ts(hit.effective_from),
    }


def _iso_to_ts(value: str | None) -> int:
    """ISO-дата -> unix-секунды (для диапазонного фильтра по датам)."""
    if not value:
        return 0
    from datetime import datetime, timezone

    try:
        s = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:  # noqa: BLE001
        return 0


# --------------------------------------------------------------------------- #
# Поиск
# --------------------------------------------------------------------------- #
def dense_search(
    vector: list[float],
    limit: int = 50,
    acl_groups: list[str] | None = None,
    as_of: str | None = None,
    doc_types: list[str] | None = None,
) -> list[Hit]:
    """Плотный поиск с фильтрами по ACL / датам / типу документа."""
    query_filter = _build_filter(acl_groups, as_of, doc_types)
    client = get_client()
    name = settings.qdrant_collection

    points = _query_points(client, name, vector, limit, query_filter)

    hits: list[Hit] = []
    for p in points:
        payload = p.payload or {}
        hits.append(
            Hit(
                chunk_id=payload.get("chunk_id", str(p.id)),
                doc_id=int(payload.get("doc_id", 0)),
                version=int(payload.get("version", 0)),
                chunk_no=int(payload.get("chunk_no", 0)),
                title=payload.get("title", ""),
                section=payload.get("section", "") or "",
                page=payload.get("page"),
                acl_group=payload.get("acl_group", ""),
                doc_type=payload.get("doc_type", ""),
                effective_from=payload.get("effective_from"),
                text=payload.get("text", ""),
                checksum=payload.get("checksum", ""),
                dense_score=float(getattr(p, "score", 0.0) or 0.0),
            )
        )
    return hits


def _query_points(client, name, vector, limit, query_filter):
    """Совместимость версий qdrant-client: query_points -> search."""
    try:
        resp = client.query_points(
            collection_name=name,
            query=vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return list(resp.points)
    except (AttributeError, TypeError):
        return list(
            client.search(
                collection_name=name,
                query_vector=vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
        )


def _build_filter(
    acl_groups: list[str] | None,
    as_of: str | None,
    doc_types: list[str] | None,
) -> Filter | None:
    """Собрать фильтр Qdrant из ACL / даты / типов документа."""
    must: list[Any] = []
    if acl_groups:
        must.append(FieldCondition(key="acl_group", match=MatchAny(any=list(acl_groups))))
    if doc_types:
        must.append(FieldCondition(key="doc_type", match=MatchAny(any=list(doc_types))))
    if as_of:
        must.append(
            FieldCondition(
                key="effective_from_ts",
                range=Range(lte=_iso_to_ts(as_of)),
            )
        )
    return Filter(must=must) if must else None


# --------------------------------------------------------------------------- #
# Удаление
# --------------------------------------------------------------------------- #
def delete_document(doc_id: int, version: int | None = None) -> None:
    """Удалить точки документа (или конкретной версии)."""
    must = [FieldCondition(key="doc_id", match=MatchValue(value=int(doc_id)))]
    if version is not None:
        must.append(FieldCondition(key="version", match=MatchValue(value=int(version))))
    try:
        get_client().delete(
            collection_name=settings.qdrant_collection,
            points_selector=FilterSelector(filter=Filter(must=must)),
        )
        logger.debug("Qdrant delete: doc_id=%s version=%s", doc_id, version)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Не удалось удалить точки Qdrant doc_id=%s: %s", doc_id, exc)


def ping() -> bool:
    """Проверка доступности Qdrant (для /health)."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{settings.qdrant_url.rstrip('/')}/collections")
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False
