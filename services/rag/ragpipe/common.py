"""Общие утилиты: логирование, ретраи, метрики, id-хелперы, общие структуры.

Здесь же определён датакласс Hit — единый результат поиска для всех каналов
(плотный, лексический, гибридный), чтобы retrieval.py мог свободно их сливать.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Iterable, TypeVar

_LOG_CONFIGURED = False
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

# Пространство имён для детерминированных UUID точек Qdrant.
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "ragpipe.reg_chunks")

T = TypeVar("T")


# --------------------------------------------------------------------------- #
# Логирование
# --------------------------------------------------------------------------- #
def setup_logging(level: int = logging.INFO) -> None:
    """Настроить корневой логгер один раз на процесс."""
    global _LOG_CONFIGURED
    if _LOG_CONFIGURED:
        return
    logging.basicConfig(level=level, format=_LOG_FORMAT)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    _LOG_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Получить именованный логгер (с однократной инициализацией формата)."""
    setup_logging()
    return logging.getLogger(name)


# --------------------------------------------------------------------------- #
# Ретраи
# --------------------------------------------------------------------------- #
def call_with_retry(
    func: Callable[..., T],
    *args: Any,
    times: int = 4,
    base_delay: float = 0.5,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    logger: logging.Logger | None = None,
    what: str = "operation",
    **kwargs: Any,
) -> T:
    """Вызвать функцию с ретраями и экспоненциальной задержкой.

    Последняя попытка пробрасывает исключение наружу.
    """
    delay = base_delay
    last_exc: BaseException | None = None
    for attempt in range(1, times + 1):
        try:
            return func(*args, **kwargs)
        except exceptions as exc:  # noqa: PERF203
            last_exc = exc
            if logger is not None:
                logger.warning("%s: попытка %d/%d не удалась: %s", what, attempt, times, exc)
            if attempt < times:
                time.sleep(delay)
                delay *= backoff
    assert last_exc is not None
    raise last_exc


def retryable(
    times: int = 4,
    base_delay: float = 0.5,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Декоратор-обёртка над call_with_retry."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return call_with_retry(
                func, *args,
                times=times,
                base_delay=base_delay,
                backoff=backoff,
                exceptions=exceptions,
                logger=get_logger(func.__module__),
                what=func.__qualname__,
                **kwargs,
            )

        return wrapper

    return decorator


# --------------------------------------------------------------------------- #
# Id-хелперы
# --------------------------------------------------------------------------- #
def sha1_hex(data: str | bytes) -> str:
    """sha1 в hex (для chunk_id и ключей кэша)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha1(data).hexdigest()


def sha256_hex(data: str | bytes) -> str:
    """sha256 в hex (для checksum содержимого)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def chunk_id_of(doc_id: int, version: int, chunk_no: int) -> str:
    """Детерминированный chunk_id: sha1(doc_id|version|chunk_no)."""
    return sha1_hex(f"{doc_id}|{version}|{chunk_no}")


def point_id_of(doc_id: int, version: int, chunk_no: int) -> str:
    """Детерминированный id точки Qdrant: UUID5 от 'doc_id|version|chunk_no'."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{doc_id}|{version}|{chunk_no}"))


# --------------------------------------------------------------------------- #
# Метрики пайплайна (таблица public.pipeline_metric)
# --------------------------------------------------------------------------- #
def record_metric(metric: str, value: float, labels: dict[str, Any] | None = None) -> None:
    """Записать метрику в pipeline_metric (без падения при ошибке БД).

    Для батч-прогонов предпочтительнее `record_metrics(conn, ...)` — там запись
    идёт в рамках уже открытого соединения.
    """
    logger = get_logger(__name__)
    try:
        from . import db  # локальный импорт, чтобы не плодить циклы

        with db.connection() as conn:
            record_metrics(conn, [(metric, value, labels or {})])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Не удалось записать метрику %s: %s", metric, exc)


def record_metrics(conn: Any, items: Iterable[tuple[str, float, dict[str, Any]]]) -> None:
    """Записать пачку метрик в pipeline_metric в рамках соединения conn."""
    for metric, value, labels in items:
        conn.execute(
            "INSERT INTO public.pipeline_metric (metric, labels, value) "
            "VALUES (%s, %s::jsonb, %s)",
            (metric, json.dumps(labels or {}, ensure_ascii=False), float(value)),
        )


# --------------------------------------------------------------------------- #
# Общие структуры
# --------------------------------------------------------------------------- #
@dataclass
class Hit:
    """Единица результата поиска (чанк) с разложенными по каналам скорами."""

    chunk_id: str
    doc_id: int
    version: int
    chunk_no: int
    title: str = ""
    section: str = ""
    page: int | None = None
    acl_group: str = ""
    doc_type: str = ""
    effective_from: str | None = None
    text: str = ""
    checksum: str = ""

    # Скоры каждого этапа (заполняются по мере обработки)
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Сериализация для API."""
        return asdict(self)


@dataclass
class SearchResult:
    """Результат гибридного поиска: хиты + замеры времени по этапам."""

    hits: list[Hit] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
