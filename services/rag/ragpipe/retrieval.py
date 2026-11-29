"""Гибридный поиск: dense + sparse + RRF-слияние + опциональный rerank.

Шаги:
  1) embed query;
  2) dense top-N из Qdrant;
  3) sparse top-N (PostgreSQL FTS / OpenSearch);
  4) RRF-слияние (k=60) -> top-M;
  5) если TEI доступен — cross-encoder rerank;
  6) вернуть top-k с раздельными скорами по каналам.

Guardrail: если максимальный final_score ниже порога — вернуть пустой список
(сигнал «не нашёл»).
"""

from __future__ import annotations

import time

from . import vectorstore, lexical, rerank as rerank_mod
from .config import settings
from .common import get_logger, Hit, SearchResult
from .embeddings import embed_texts

logger = get_logger(__name__)


def _rrf_fuse(hit_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: слить ранжированные списки в один.

    Скор для чанка = sum(1 / (k + rank)) по всем спискам, где он встретился.
    Метаданные берём из первого списка, где встретился чанк.
    """
    merged: dict[str, Hit] = {}
    rrf: dict[str, float] = {}

    for hit_list in hit_lists:
        for rank, hit in enumerate(hit_list, start=1):
            key = hit.chunk_id
            if key not in merged:
                merged[key] = hit
            rrf[key] = rrf.get(key, 0.0) + 1.0 / (k + rank)

    for key, hit in merged.items():
        hit.rrf_score = rrf[key]

    result = sorted(merged.values(), key=lambda h: h.rrf_score, reverse=True)
    return result


def hybrid_search(
    query: str,
    k: int = 5,
    acl_groups: list[str] | None = None,
    as_of: str | None = None,
    doc_types: list[str] | None = None,
    use_rerank: bool = True,
    score_threshold: float | None = None,
) -> SearchResult:
    """Гибридный поиск по запросу; возвращает SearchResult (hits + timings)."""
    timings: dict[str, float] = {}
    if not query or not query.strip():
        return SearchResult(hits=[], timings=timings)

    # 1) Эмбеддинг запроса
    t0 = time.perf_counter()
    vector = embed_texts([query], kind="query")[0]
    timings["embed_ms"] = (time.perf_counter() - t0) * 1000

    # 2) Плотный поиск
    t0 = time.perf_counter()
    try:
        dense = vectorstore.dense_search(
            vector, limit=settings.dense_top,
            acl_groups=acl_groups, as_of=as_of, doc_types=doc_types,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Dense-поиск не удался: %s", exc)
        dense = []
    timings["dense_ms"] = (time.perf_counter() - t0) * 1000

    # 3) Лексический поиск
    t0 = time.perf_counter()
    try:
        sparse = lexical.sparse_search(
            query, limit=settings.sparse_top,
            acl_groups=acl_groups, as_of=as_of, doc_types=doc_types,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sparse-поиск не удался: %s", exc)
        sparse = []
    timings["sparse_ms"] = (time.perf_counter() - t0) * 1000

    # Обогащаем dense-метаданными: sparse-хиты могут не иметь текста (pg даёт)
    dense_by_id = {h.chunk_id: h for h in dense}
    for s in sparse:
        if s.chunk_id in dense_by_id and not s.text:
            s.text = dense_by_id[s.chunk_id].text

    # 4) RRF-слияние
    t0 = time.perf_counter()
    fused = _rrf_fuse([dense, sparse], k=settings.rrf_k)[:settings.rrf_top]
    for hit in fused:
        hit.final_score = hit.rrf_score
    timings["rrf_ms"] = (time.perf_counter() - t0) * 1000

    # 5) Rerank (если доступен)
    rerank_applied = False
    if use_rerank and fused and rerank_mod.is_available():
        t0 = time.perf_counter()
        fused = rerank_mod.rerank(query, fused)
        if fused and fused[0].rerank_score is not None:
            rerank_applied = True
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

    # Guardrail по порогу
    threshold = score_threshold
    if threshold is None:
        threshold = settings.score_threshold_rerank if rerank_applied else settings.score_threshold_rrf
    if fused and fused[0].final_score < threshold:
        logger.info("Поиск: максимальный скор %.4f ниже порога %.4f — пустой ответ",
                    fused[0].final_score, threshold)
        return SearchResult(hits=[], timings=timings)

    return SearchResult(hits=fused[:k], timings=timings)


def dense_only(query: str, k: int = 5, acl_groups=None, as_of=None, doc_types=None) -> list[Hit]:
    """Только плотный поиск (для оценки ретриверов)."""
    vector = embed_texts([query], kind="query")[0]
    return vectorstore.dense_search(
        vector, limit=k, acl_groups=acl_groups, as_of=as_of, doc_types=doc_types,
    )


def bm25_only(query: str, k: int = 5, acl_groups=None, as_of=None, doc_types=None) -> list[Hit]:
    """Только лексический поиск (для оценки ретриверов)."""
    return lexical.sparse_search(
        query, limit=k, acl_groups=acl_groups, as_of=as_of, doc_types=doc_types,
    )
