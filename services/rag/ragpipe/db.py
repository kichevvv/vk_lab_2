"""Подключение к PostgreSQL (источник + аналитический слой).

Используется psycopg 3. Отдельный пул не нужен: сервис работает в контейнере
с небольшим числом параллельных запросов.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

from .config import settings
from .common import get_logger

logger = get_logger(__name__)


def connect(autocommit: bool = False) -> psycopg.Connection:
    """Открыть соединение с PostgreSQL (dict-строки, таймаут на коннект)."""
    return psycopg.connect(
        host=settings.pg_host,
        port=settings.pg_port,
        user=settings.pg_user,
        password=settings.pg_password,
        dbname=settings.pg_db,
        row_factory=dict_row,
        autocommit=autocommit,
        connect_timeout=10,
    )


@contextmanager
def connection(autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Контекстный менеджер соединения с коммитом/роллбэком.

    При штатном выходе — commit (если не autocommit), при исключении — rollback.
    """
    conn = connect(autocommit=autocommit)
    try:
        yield conn
        if not autocommit:
            conn.commit()
    except Exception:
        if not autocommit:
            conn.rollback()
        raise
    finally:
        conn.close()


def ping() -> bool:
    """Проверка доступности БД (для /health)."""
    try:
        with connection() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("PostgreSQL недоступен: %s", exc)
        return False


def wait_for_postgres(timeout: int = 180, poll: float = 2.0) -> bool:
    """Дождаться готовности PostgreSQL (с таймаутом)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ping():
            logger.info("PostgreSQL готов")
            return True
        time.sleep(poll)
    logger.error("PostgreSQL не поднялся за %s c", timeout)
    return False


def fetch_all(sql: str, params: tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
    """Выполнить SELECT и вернуть список dict-строк."""
    with connection() as conn:
        cur = conn.execute(sql, params or ())
        return cur.fetchall()


def fetch_one(sql: str, params: tuple[Any, ...] | None = None) -> dict[str, Any] | None:
    """Выполнить SELECT и вернуть первую dict-строку (или None)."""
    with connection() as conn:
        cur = conn.execute(sql, params or ())
        return cur.fetchone()


def execute(sql: str, params: tuple[Any, ...] | None = None) -> int:
    """Выполнить запись и вернуть число затронутых строк."""
    with connection() as conn:
        cur = conn.execute(sql, params or ())
        return cur.rowcount
