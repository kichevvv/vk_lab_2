"""Конфигурация сервиса.

Все значения читаются из переменных окружения (их задаёт docker-compose),
но у каждой есть осмысленное значение по умолчанию — сервис должен
запускаться и вне compose.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any


def _get(name: str, default: str) -> str:
    """Прочитать строковую переменную окружения с дефолтом."""
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _get_int(name: str, default: int) -> int:
    """Прочитать целочисленную переменную окружения с дефолтом."""
    try:
        return int(_get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    """Прочитать число с плавающей точкой из окружения."""
    try:
        return float(_get(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Настройки сервиса (иммутабельный снимок окружения)."""

    # --- PostgreSQL (источник + аналитический слой) ---
    pg_host: str = _get("PG_HOST", "postgres")
    pg_port: int = _get_int("PG_PORT", 5432)
    pg_user: str = _get("PG_USER", "dms")
    pg_password: str = _get("PG_PASSWORD", "dms")
    pg_db: str = _get("PG_DB", "dms")

    # --- MinIO / S3 (lakehouse bronze/silver/gold) ---
    minio_endpoint: str = _get("MINIO_ENDPOINT", "http://minio:9000")
    minio_access_key: str = _get("MINIO_ACCESS_KEY", "minioadmin")
    minio_secret_key: str = _get("MINIO_SECRET_KEY", "minioadmin")

    # --- Redpanda / Kafka ---
    kafka_bootstrap: str = _get("KAFKA_BOOTSTRAP", "redpanda:29092")

    # --- Qdrant ---
    qdrant_url: str = _get("QDRANT_URL", "http://qdrant:6333")

    # --- Redis (кэш эмбеддингов) ---
    redis_url: str = _get("REDIS_URL", "redis://redis:6379/0")

    # --- OpenSearch (опциональный BM25-бэкенд) ---
    opensearch_url: str = _get("OPENSEARCH_URL", "http://opensearch:9200")

    # --- Text Embeddings Inference / reranker ---
    tei_url: str = _get("TEI_URL", "http://tei:80")

    # --- Ollama (генерация) ---
    ollama_url: str = _get("OLLAMA_URL", "http://ollama:11434")

    # --- Модель эмбеддингов ---
    embedding_backend: str = _get("EMBEDDING_BACKEND", "hash")  # hash | tei
    embedding_model: str = _get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    embedding_dim: int = _get_int("EMBEDDING_DIM", 384)

    # --- Лексический бэкенд ---
    lexical_backend: str = _get("LEXICAL_BACKEND", "pg")  # pg | opensearch

    # --- Генерация ---
    llm_model: str = _get("LLM_MODEL", "qwen2.5:3b")

    # --- Buckets ---
    bucket_bronze: str = _get("BUCKET_BRONZE", "bronze")
    bucket_silver: str = _get("BUCKET_SILVER", "silver")
    bucket_gold: str = _get("BUCKET_GOLD", "gold")

    # --- Пайплайн / поиск (константы реализации) ---
    qdrant_collection: str = _get("QDRANT_COLLECTION", "reg_chunks")
    opensearch_index: str = _get("OPENSEARCH_INDEX", "reg_chunks")
    kafka_group_id: str = _get("KAFKA_GROUP_ID", "rag-cdc")
    kafka_topic_documents: str = _get("KAFKA_TOPIC_DOCUMENTS", "dms.public.documents")
    kafka_topic_versions: str = _get("KAFKA_TOPIC_VERSIONS", "dms.public.document_versions")

    # Чанкинг
    chunk_target_tokens: int = _get_int("CHUNK_TARGET_TOKENS", 800)
    chunk_overlap: float = _get_float("CHUNK_OVERLAP", 0.15)
    chunk_min_tokens: int = _get_int("CHUNK_MIN_TOKENS", 50)
    chars_per_token: float = _get_float("CHARS_PER_TOKEN", 3.5)

    # Поиск
    dense_top: int = _get_int("DENSE_TOP", 50)
    sparse_top: int = _get_int("SPARSE_TOP", 50)
    rrf_k: int = _get_int("RRF_K", 60)
    rrf_top: int = _get_int("RRF_TOP", 20)
    score_threshold_rerank: float = _get_float("SCORE_THRESHOLD_RERANK", 0.35)
    score_threshold_rrf: float = _get_float("SCORE_THRESHOLD_RRF", 0.0)

    # CDC
    cdc_late_threshold_sec: int = _get_int("CDC_LATE_THRESHOLD_SEC", 300)

    # Роль инстанса (api/batch/stream) — приходит из compose
    service_role: str = _get("SERVICE_ROLE", "api")

    def as_dict(self) -> dict[str, Any]:
        """Словарь настроек (для /health)."""
        return asdict(self)

    def backends(self) -> dict[str, Any]:
        """Краткая сводка активных бэкендов (для /health и /)."""
        return {
            "embedding_backend": self.embedding_backend,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "lexical_backend": self.lexical_backend,
            "llm_model": self.llm_model,
            "service_role": self.service_role,
        }


settings = Settings()
