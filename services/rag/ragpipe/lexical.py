"""Лексический поиск (BM25-подобный): PostgreSQL FTS либо OpenSearch.

Единый интерфейс sparse_search(query, limit, acl_groups, as_of, doc_types).
Бэкенд выбирается из LEXICAL_BACKEND; если OpenSearch недоступен — тихий
откат на PostgreSQL FTS с предупреждением в логе.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from . import db
from .config import settings
from .common import get_logger, Hit

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

_RESOLVED_BACKEND: str | None = None


# --------------------------------------------------------------------------- #
# Выбор бэкенда
# --------------------------------------------------------------------------- #
def resolve_backend() -> str:
    """Определить активный лексический бэкенд ('pg' или 'opensearch')."""
    global _RESOLVED_BACKEND
    if _RESOLVED_BACKEND is not None:
        return _RESOLVED_BACKEND

    if settings.lexical_backend == "opensearch":
        if _opensearch_available():
            _RESOLVED_BACKEND = "opensearch"
            logger.info("Лексический бэкенд: OpenSearch")
        else:
            _RESOLVED_BACKEND = "pg"
            logger.warning("OpenSearch недоступен — откат на PostgreSQL FTS")
    else:
        _RESOLVED_BACKEND = "pg"
        logger.info("Лексический бэкенд: PostgreSQL FTS")
    return _RESOLVED_BACKEND


def _opensearch_available() -> bool:
    """Проверка доступности OpenSearch."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(settings.opensearch_url.rstrip("/"))
        return resp.status_code < 500
    except Exception as exc:  # noqa: BLE001
        logger.debug("OpenSearch недоступен: %s", exc)
        return False


def ping() -> bool:
    """Проверка активного лексического бэкенда (для /health)."""
    backend = resolve_backend()
    if backend == "opensearch":
        return _opensearch_available()
    return db.ping()


# --------------------------------------------------------------------------- #
# Публичный интерфейс
# --------------------------------------------------------------------------- #
def sparse_search(
    query: str,
    limit: int = 50,
    acl_groups: list[str] | None = None,
    as_of: str | None = None,
    doc_types: list[str] | None = None,
) -> list[Hit]:
    """Лексический поиск по запросу с фильтрами ACL/даты/тип."""
    if not query or not query.strip():
        return []
    if resolve_backend() == "opensearch":
        try:
            return _os_search(query, limit, acl_groups, as_of, doc_types)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ошибка OpenSearch, откат на PostgreSQL FTS: %s", exc)
    return _pg_search(query, limit, acl_groups, as_of, doc_types)


# --------------------------------------------------------------------------- #
# PostgreSQL FTS
# --------------------------------------------------------------------------- #
def _tsquery_from(query: str) -> str:
    """Безопасно превратить пользовательский запрос в to_tsquery-выражение.

    Токены только из букв/цифр (без операторов), соединяются через ' | ',
    каждый — с префиксным поиском ':*'.
    """
    tokens = [t for t in _TOKEN_RE.findall(query.lower()) if t]
    return " | ".join(f"{t}:*" for t in tokens)


def _pg_search(
    query: str,
    limit: int,
    acl_groups: list[str] | None,
    as_of: str | None,
    doc_types: list[str] | None,
) -> list[Hit]:
    """Поиск по chunk_index: to_tsquery('russian') + ts_rank_cd."""
    tsq = _tsquery_from(query)
    if not tsq:
        return []

    conditions = ["ci.tsv @@ q.query"]
    params: list[Any] = [tsq]

    if acl_groups:
        conditions.append("ci.acl_group = ANY(%s)")
        params.append(list(acl_groups))
    if as_of:
        conditions.append("(ci.effective_from IS NULL OR ci.effective_from <= %s::timestamptz)")
        params.append(as_of)
    if doc_types:
        conditions.append(
            "EXISTS (SELECT 1 FROM public.dim_document dd "
            "WHERE dd.doc_id = ci.doc_id AND dd.version = ci.version "
            "AND dd.doc_type = ANY(%s))"
        )
        params.append(list(doc_types))

    where = " AND ".join(conditions)
    sql = f"""
        WITH q AS (SELECT to_tsquery('russian', %s) AS query)
        SELECT ci.chunk_id, ci.doc_id, ci.version, ci.chunk_no, ci.title, ci.section,
               ci.page, ci.acl_group, ci.effective_from, ci.content, ci.checksum,
               ts_rank_cd(ci.tsv, q.query) AS score
        FROM public.chunk_index ci, q
        WHERE {where}
        ORDER BY score DESC
        LIMIT %s
    """
    params.append(limit)

    rows = db.fetch_all(sql, tuple(params))
    return [_row_to_hit(r) for r in rows]


def _row_to_hit(row: dict[str, Any]) -> Hit:
    """dict-строку chunk_index -> Hit."""
    eff = row.get("effective_from")
    return Hit(
        chunk_id=row["chunk_id"],
        doc_id=int(row["doc_id"]),
        version=int(row["version"]),
        chunk_no=int(row["chunk_no"]),
        title=row.get("title") or "",
        section=row.get("section") or "",
        page=row.get("page"),
        acl_group=row.get("acl_group") or "",
        doc_type=row.get("doc_type") or "",
        effective_from=eff.isoformat() if hasattr(eff, "isoformat") else eff,
        text=row.get("content") or "",
        checksum=row.get("checksum") or "",
        sparse_score=float(row.get("score") or 0.0),
    )


# --------------------------------------------------------------------------- #
# OpenSearch
# --------------------------------------------------------------------------- #
def _os_client():
    """Клиент opensearch-py (без TLS, локальный стенд)."""
    from opensearchpy import OpenSearch

    return OpenSearch(hosts=[settings.opensearch_url], timeout=30)


def ensure_index() -> None:
    """Создать индекс OpenSearch с русским анализатором (если бэкенд активен)."""
    if resolve_backend() != "opensearch":
        return
    client = _os_client()
    index = settings.opensearch_index
    if client.indices.exists(index=index):
        return
    mapping = {
        "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "integer"},
                "version": {"type": "integer"},
                "chunk_no": {"type": "integer"},
                "acl_group": {"type": "keyword"},
                "doc_type": {"type": "keyword"},
                "is_current": {"type": "boolean"},
                "page": {"type": "integer"},
                "effective_from": {"type": "date", "format": "strict_date_optional_time||epoch_millis"},
                "title": {"type": "text", "analyzer": "russian"},
                "section": {"type": "text", "analyzer": "russian"},
                "text": {"type": "text", "analyzer": "russian"},
                "checksum": {"type": "keyword"},
            }
        },
    }
    client.indices.create(index=index, body=mapping)
    logger.info("Индекс OpenSearch '%s' создан", index)


def index_chunks(hits: list[Hit]) -> int:
    """Проиндексировать чанки в OpenSearch (если бэкенд активен)."""
    if resolve_backend() != "opensearch" or not hits:
        return 0
    client = _os_client()
    ops: list[dict[str, Any]] = []
    for hit in hits:
        ops.append({"index": {"_index": settings.opensearch_index, "_id": hit.chunk_id}})
        ops.append(
            {
                "chunk_id": hit.chunk_id,
                "doc_id": int(hit.doc_id),
                "version": int(hit.version),
                "chunk_no": int(hit.chunk_no),
                "acl_group": hit.acl_group,
                "doc_type": hit.doc_type,
                "is_current": True,
                "page": hit.page,
                "effective_from": hit.effective_from,
                "title": hit.title,
                "section": hit.section,
                "text": hit.text,
                "checksum": hit.checksum,
            }
        )
    if ops:
        client.bulk(body=ops, refresh=True)
    return len(hits)


def delete_document(doc_id: int, version: int | None = None) -> None:
    """Удалить документ из OpenSearch (если бэкенд активен)."""
    if resolve_backend() != "opensearch":
        return
    must: list[dict[str, Any]] = [{"term": {"doc_id": int(doc_id)}}]
    if version is not None:
        must.append({"term": {"version": int(version)}})
    try:
        _os_client().delete_by_query(
            index=settings.opensearch_index,
            body={"query": {"bool": {"must": must}}},
            refresh=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("OpenSearch delete_by_query не удался: %s", exc)


def _os_search(
    query: str,
    limit: int,
    acl_groups: list[str] | None,
    as_of: str | None,
    doc_types: list[str] | None,
) -> list[Hit]:
    """multi_match по title^2 и text + фильтры."""
    filters: list[dict[str, Any]] = []
    if acl_groups:
        filters.append({"terms": {"acl_group": list(acl_groups)}})
    if doc_types:
        filters.append({"terms": {"doc_type": list(doc_types)}})
    if as_of:
        filters.append({"range": {"effective_from": {"lte": as_of}}})

    body: dict[str, Any] = {
        "size": limit,
        "query": {
            "bool": {
                "must": [
                    {"multi_match": {"query": query, "fields": ["title^2", "text", "section"]}}
                ],
                "filter": filters,
            }
        },
    }
    resp = _os_client().search(index=settings.opensearch_index, body=body)
    hits: list[Hit] = []
    for item in resp.get("hits", {}).get("hits", []):
        src = item.get("_source", {})
        hits.append(
            Hit(
                chunk_id=src.get("chunk_id", item.get("_id", "")),
                doc_id=int(src.get("doc_id", 0)),
                version=int(src.get("version", 0)),
                chunk_no=int(src.get("chunk_no", 0)),
                title=src.get("title", ""),
                section=src.get("section", ""),
                page=src.get("page"),
                acl_group=src.get("acl_group", ""),
                doc_type=src.get("doc_type", ""),
                effective_from=src.get("effective_from"),
                text=src.get("text", ""),
                checksum=src.get("checksum", ""),
                sparse_score=float(item.get("_score") or 0.0),
            )
        )
    return hits
