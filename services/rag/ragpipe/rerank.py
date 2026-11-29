"""Cross-encoder rerank через TEI /rerank (опционально).

Если TEI недоступен — функция rerank возвращает исходный список без изменений,
а retrieval.py просто пропускает этап реаранжировки.
"""

from __future__ import annotations

import time

import httpx

from .config import settings
from .common import get_logger, Hit

logger = get_logger(__name__)

_AVAIL_CACHE: tuple[float, bool] | None = None
_AVAIL_TTL = 15.0


def is_available() -> bool:
    """Доступен ли TEI-реранкер (результат кэшируется на 15 секунд)."""
    global _AVAIL_CACHE
    now = time.time()
    if _AVAIL_CACHE and now - _AVAIL_CACHE[0] < _AVAIL_TTL:
        return _AVAIL_CACHE[1]
    ok = _check()
    _AVAIL_CACHE = (now, ok)
    return ok


def _check() -> bool:
    """Проверить эндпоинт /rerank у TEI."""
    base = settings.tei_url.rstrip("/")
    for path in ("/health", "/info"):
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(base + path)
            if resp.status_code < 500:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def rerank(query: str, hits: list[Hit], top_n: int | None = None) -> list[Hit]:
    """Переупорядочить хиты cross-encoder'ом TEI /rerank.

    Заполняет hit.rerank_score и hit.final_score. При ошибке возвращает
    исходный список (без переупорядочивания).
    """
    if not hits:
        return hits
    url = f"{settings.tei_url.rstrip('/')}/rerank"
    payload = {
        "query": query,
        "texts": [h.text for h in hits],
        "raw_scores": False,
    }
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Rerank недоступен: %s", exc)
        return hits

    results = data.get("results", data) if isinstance(data, dict) else data
    scored: list[Hit] = []
    for item in results:
        idx = int(item.get("index", 0))
        score = float(item.get("score", 0.0))
        if 0 <= idx < len(hits):
            hit = hits[idx]
            hit.rerank_score = score
            hit.final_score = score
            scored.append(hit)

    scored.sort(key=lambda h: h.final_score, reverse=True)
    return scored[:top_n] if top_n else scored
