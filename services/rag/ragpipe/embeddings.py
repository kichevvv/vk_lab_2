"""Эмбеддинги: клиент TEI + детерминированный hash-fallback + кэш в Redis.

Публичная функция: embed_texts(texts, kind) -> list[list[float]].
  * kind='query'   -> префикс "query: "   (обязательно для e5-моделей)
  * kind='passage' -> префикс "passage: "

Бэкенд выбирается EMBEDDING_BACKEND: 'tei' (реальная модель) или 'hash'
(детерминированный fallback, работает без сети/GPU). Если TEI недоступен —
тихий откат на hash, базовый сценарий не ломается.
"""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Literal

import httpx
import numpy as np

from .config import settings
from .common import get_logger, sha1_hex, call_with_retry

logger = get_logger(__name__)

Kind = Literal["passage", "query"]
BATCH_SIZE = 32

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_redis_client = None
_redis_checked = False


# --------------------------------------------------------------------------- #
# Redis-кэш
# --------------------------------------------------------------------------- #
def _get_redis():
    """Ленивая инициализация Redis. Возвращает клиент или None."""
    global _redis_client, _redis_checked
    if _redis_checked:
        return _redis_client
    _redis_checked = True
    try:
        import redis  # noqa: WPS433

        client = redis.from_url(settings.redis_url, decode_responses=False)
        client.ping()
        _redis_client = client
        logger.info("Redis-кэш эмбеддингов подключён")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis недоступен, кэш эмбеддингов отключён: %s", exc)
        _redis_client = None
    return _redis_client


def _cache_key(text: str, kind: str) -> str:
    """Ключ кэша: emb:{model}:{kind}:{sha1(text)}."""
    return f"emb:{settings.embedding_model}:{kind}:{sha1_hex(text)}"


def _cache_get(client, key: str) -> list[float] | None:
    """Достать вектор из кэша (base64 от float32)."""
    if client is None:
        return None
    try:
        raw = client.get(key)
        if raw is None:
            return None
        arr = np.frombuffer(base64.b64decode(raw), dtype=np.float32)
        return arr.astype(float).tolist()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Ошибка чтения кэша: %s", exc)
        return None


def _cache_set(client, key: str, vector: list[float]) -> None:
    """Положить вектор в кэш (base64 от float32)."""
    if client is None:
        return
    try:
        arr = np.asarray(vector, dtype=np.float32)
        client.set(key, base64.b64encode(arr.tobytes()))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Ошибка записи кэша: %s", exc)


# --------------------------------------------------------------------------- #
# Публичный API
# --------------------------------------------------------------------------- #
def embed_texts(texts: list[str], kind: Kind = "passage") -> list[list[float]]:
    """Посчитать эмбеддинги для списка текстов (длина = EMBEDDING_DIM)."""
    if not texts:
        return []

    client = _get_redis()
    results: list[list[float] | None] = [None] * len(texts)
    keys = [_cache_key(t, kind) for t in texts]

    missing: list[int] = []
    for i, key in enumerate(keys):
        cached = _cache_get(client, key)
        if cached is not None:
            results[i] = cached
        else:
            missing.append(i)

    for start in range(0, len(missing), BATCH_SIZE):
        batch_idx = missing[start:start + BATCH_SIZE]
        batch_texts = [texts[i] for i in batch_idx]
        vectors = _embed_batch(batch_texts, kind)
        for i, vec in zip(batch_idx, vectors):
            results[i] = vec
            _cache_set(client, keys[i], vec)

    # Страховка: если что-то осталось None — добиваем hash-векторами
    for i, vec in enumerate(results):
        if vec is None:
            results[i] = _embed_hash([texts[i]])[0]

    return [v for v in results if v is not None]


def _embed_batch(texts: list[str], kind: Kind) -> list[list[float]]:
    """Посчитать эмбеддинги для батча, выбрав бэкенд."""
    if settings.embedding_backend == "tei":
        try:
            return _embed_tei(texts, kind)
        except Exception as exc:  # noqa: BLE001
            logger.warning("TEI недоступен, откат на hash-эмбеддинги: %s", exc)
    return _embed_hash(texts)


# --------------------------------------------------------------------------- #
# TEI
# --------------------------------------------------------------------------- #
def _embed_tei(texts: list[str], kind: Kind) -> list[list[float]]:
    """POST {TEI_URL}/embed с e5-префиксами."""
    prefix = "query: " if kind == "query" else "passage: "
    payload = {"inputs": [prefix + t for t in texts]}
    url = f"{settings.tei_url.rstrip('/')}/embed"

    def _do() -> list[list[float]]:
        resp = httpx.post(url, json=payload, timeout=60.0)
        resp.raise_for_status()
        data = resp.json()
        return [[float(x) for x in vec] for vec in data]

    return call_with_retry(_do, times=3, base_delay=0.5, logger=logger, what="TEI /embed")


# --------------------------------------------------------------------------- #
# Hash-fallback (hashing trick)
# --------------------------------------------------------------------------- #
def _tokenize(text: str) -> list[str]:
    """Разбить текст на токены-слова (поддержка кириллицы), в нижнем регистре."""
    return _TOKEN_RE.findall(text.lower())


def _sha1_int(value: str) -> int:
    """sha1-хэш строки как целое число."""
    return int.from_bytes(hashlib.sha1(value.encode("utf-8")).digest(), "big")


def _embed_hash(texts: list[str]) -> list[list[float]]:
    """Детерминированные лексические эмбеддинги (hashing trick) + L2-нормировка.

    Для каждого токена берём два хэша: индекс и знак. Одинаковые слова дают
    близкие вектора, поэтому поиск по лексике осмыслен.
    """
    dim = settings.embedding_dim
    out: list[list[float]] = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float64)
        for token in _tokenize(text):
            h1 = _sha1_int(token + "|a")
            h2 = _sha1_int(token + "|b")
            idx = h1 % dim
            sign = 1.0 if (h2 & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        out.append(vec.astype(float).tolist())
    return out


def embedding_dim() -> int:
    """Размерность эмбеддингов (из настроек)."""
    return settings.embedding_dim
