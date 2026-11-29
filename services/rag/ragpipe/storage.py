"""Объектное хранилище MinIO/S3 (boto3): слои bronze -> silver -> gold.

  * bronze — исходные файлы документов;
  * silver — JSONL с чанками (silver/chunks/{doc_id}/v{version}.jsonl);
  * gold   — снапшоты «ответопригодных» записей и датасет оценки.
"""

from __future__ import annotations

import time
from typing import Any

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from .config import settings
from .common import get_logger

logger = get_logger(__name__)

_client = None


def get_client():
    """Ленивый singleton S3-клиента (MinIO, path-style)."""
    global _client
    if _client is None:
        _client = boto3.client(
            "s3",
            endpoint_url=settings.minio_endpoint,
            aws_access_key_id=settings.minio_access_key,
            aws_secret_access_key=settings.minio_secret_key,
            region_name="us-east-1",
            config=Config(signature_version="s3v4", retries={"max_attempts": 5}),
        )
    return _client


def ensure_buckets() -> None:
    """Создать бакеты bronze/silver/gold, если их нет."""
    client = get_client()
    for bucket in (settings.bucket_bronze, settings.bucket_silver, settings.bucket_gold):
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError:
            try:
                client.create_bucket(Bucket=bucket)
                logger.info("Создан бакет '%s'", bucket)
            except ClientError as exc:  # noqa: PERF203
                logger.warning("Не удалось создать бакет '%s': %s", bucket, exc)


def ping() -> bool:
    """Проверка доступности MinIO (для /health)."""
    try:
        get_client().list_buckets()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("MinIO недоступен: %s", exc)
        return False


def wait_for_minio(timeout: int = 180, poll: float = 2.0) -> bool:
    """Дождаться готовности MinIO (с таймаутом)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ping():
            logger.info("MinIO готов")
            return True
        time.sleep(poll)
    logger.error("MinIO не поднялся за %s c", timeout)
    return False


def put_object(bucket: str, key: str, data: bytes, content_type: str | None = None) -> None:
    """Положить объект в бакет."""
    kwargs: dict[str, Any] = {"Bucket": bucket, "Key": key, "Body": data}
    if content_type:
        kwargs["ContentType"] = content_type
    get_client().put_object(**kwargs)


def get_object(bucket: str, key: str) -> bytes:
    """Прочитать объект из бакета."""
    resp = get_client().get_object(Bucket=bucket, Key=key)
    return resp["Body"].read()


def object_exists(bucket: str, key: str) -> bool:
    """Существует ли объект в бакете."""
    try:
        get_client().head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def list_objects(bucket: str, prefix: str = "") -> list[str]:
    """Список ключей в бакете с заданным префиксом."""
    client = get_client()
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


# --------------------------------------------------------------------------- #
# Хелперы слоёв
# --------------------------------------------------------------------------- #
def bronze_key(external_id: str, version: int, ext: str) -> str:
    """Ключ исходного файла в bronze."""
    return f"raw/{external_id}/v{version}.{ext.lstrip('.')}"


def silver_key(doc_id: int, version: int) -> str:
    """Ключ JSONL с чанками в silver."""
    return f"chunks/{doc_id}/v{version}.jsonl"


def gold_key(relative: str) -> str:
    """Ключ артефакта в gold (например, 'eval/golden.jsonl')."""
    return relative.lstrip("/")
