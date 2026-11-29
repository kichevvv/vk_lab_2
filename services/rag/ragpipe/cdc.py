"""CDC-консьюмер Redpanda: SCD2 + постановка задач на переиндексацию.

Читает топики dms.public.documents и dms.public.document_versions, применяет
события к dim_document (SCD Type 2 через scd2.apply_change), при не-noop
действии ставит задачу в reindex_queue и сразу переиндексирует документ.

События старше 5 минут логируются как late-arriving (но всё равно применяются,
т.к. SCD2 корректен по эффективной дате). Лаг (now - event_time) пишется в
pipeline_metric.

CLI:
  python -m ragpipe.cdc --loop           # бесконечный цикл (compose)
  python -m ragpipe.cdc --max-messages N # обработать N сообщений и выйти
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any

from . import db, scd2, ingest
from .config import settings
from .common import get_logger

logger = get_logger(__name__)

TOPICS = [settings.kafka_topic_documents, settings.kafka_topic_versions]


def _build_consumer():
    """Создать KafkaConsumer (kafka-python-ng импортируется как kafka)."""
    from kafka import KafkaConsumer  # noqa: WPS433

    return KafkaConsumer(
        *TOPICS,
        bootstrap_servers=settings.kafka_bootstrap.split(","),
        group_id=settings.kafka_group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda b: b.decode("utf-8", errors="replace") if b else None,
        consumer_timeout_ms=10000,
    )


def _event_time(payload: dict[str, Any]) -> datetime:
    """Event-time события из __source_ts_ms (fallback now)."""
    ts_ms = payload.get("__source_ts_ms") or payload.get("source_ts_ms")
    if ts_ms is not None:
        try:
            return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc)
        except (TypeError, ValueError, OSError):
            pass
    return datetime.now(timezone.utc)


def _enrich_version_event(payload: dict[str, Any]) -> dict[str, Any]:
    """Дополнить событие document_versions полями карточки из documents."""
    doc_id = payload.get("doc_id")
    if doc_id is None:
        return payload
    row = db.fetch_one(
        "SELECT title, doc_type, department, acl_group, status, current_version, "
        "object_key, checksum FROM public.documents WHERE doc_id = %s",
        (int(doc_id),),
    )
    if not row:
        return payload
    merged = {**row, **payload}
    return merged


def _process_message(msg) -> None:
    """Обработать одно сообщение CDC."""
    if not msg.value:
        return
    try:
        payload = json.loads(msg.value)
    except json.JSONDecodeError as exc:
        logger.warning("Некорректный JSON в %s: %s", msg.topic, exc)
        return

    if msg.topic.endswith("document_versions"):
        payload = _enrich_version_event(payload)

    event_time = _event_time(payload)
    lag = (datetime.now(timezone.utc) - event_time).total_seconds()
    if lag > settings.cdc_late_threshold_sec:
        logger.warning("Late-arriving событие (лаг %.0f c) doc_id=%s",
                       lag, payload.get("doc_id"))

    result = scd2.apply_change(payload)

    # Метрика лага
    try:
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO public.pipeline_metric (metric, labels, value) "
                "VALUES ('cdc_lag_sec', %s::jsonb, %s)",
                (json.dumps({"topic": msg.topic, "action": result.action}), float(lag)),
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Не удалось записать cdc_lag_sec: %s", exc)

    if result.action == "noop" or result.doc_id is None:
        return

    if result.action == "deleted":
        scd2.enqueue_reindex(result.doc_id, result.version or 0, "deleted", payload)
        ingest.remove_one(result.doc_id)
        return

    version = result.version or int(payload.get("current_version") or 1)
    scd2.enqueue_reindex(result.doc_id, version, result.action, payload)
    ingest.reindex_one(result.doc_id, version)


def consume(loop: bool = False, max_messages: int = 100) -> int:
    """Прочитать и обработать события. Возвращает число обработанных."""
    processed = 0
    last_warn = 0.0

    while True:
        consumer = None
        try:
            consumer = _build_consumer()
            logger.info("CDC-консьюмер подключён к %s, топики=%s",
                        settings.kafka_bootstrap, TOPICS)
        except Exception as exc:  # noqa: BLE001
            now = time.time()
            if now - last_warn >= 30:
                logger.warning("Kafka недоступна (%s), повтор через 5 c", exc)
                last_warn = now
            if not loop:
                return processed
            time.sleep(5)
            continue

        try:
            for msg in consumer:
                _process_message(msg)
                processed += 1
                if not loop and processed >= max_messages:
                    logger.info("Обработано %d сообщений, выход", processed)
                    consumer.close()
                    return processed
            # consumer_timeout_ms истёк — нет новых сообщений
            if not loop:
                logger.info("Нет новых сообщений (обработано %d), выход", processed)
                consumer.close()
                return processed
            logger.debug("Ожидание новых сообщений… (обработано %d)", processed)
        except Exception as exc:  # noqa: BLE001
            now = time.time()
            if now - last_warn >= 30:
                logger.warning("Ошибка чтения Kafka: %s", exc)
                last_warn = now
            time.sleep(5)
        finally:
            try:
                if consumer is not None:
                    consumer.close()
            except Exception:  # noqa: BLE001
                pass


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="RAG CDC consumer (Redpanda -> SCD2 -> reindex)")
    parser.add_argument("--loop", action="store_true", help="бесконечный цикл")
    parser.add_argument("--max-messages", type=int, default=100,
                        help="сколько сообщений обработать без --loop")
    args = parser.parse_args(argv)

    n = consume(loop=args.loop, max_messages=args.max_messages)
    print(json.dumps({"processed": n}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
