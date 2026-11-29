#!/usr/bin/env bash
# =============================================================================
#  simulate_change.sh — имитация изменения документа в источнике СЭД.
#
#  Что делает:
#    1) формирует новую (изменённую) версию текста документа;
#    2) кладёт файл в MinIO (bucket bronze) по ключу raw/{external_id}/v{N}.md;
#    3) вставляет строку в public.document_versions и обновляет
#       public.documents (current_version / checksum / object_key / updated_at).
#
#  В результате Debezium снимает изменение с WAL, публикует CDC-событие в
#  Redpanda, консьюмер применяет SCD2 и переиндексирует ТОЛЬКО этот документ.
#
#  Использование: ./scripts/simulate_change.sh [DOC_ID]   (по умолчанию 5)
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

DOC_ID="${1:-5}"
API_URL="${RAG_API_URL:-http://localhost:8000}"

echo "============================================================"
echo " Симуляция изменения документа doc_id=$DOC_ID"
echo "============================================================"

# Логика выполняется внутри контейнера rag_api: там есть psycopg, boto3 и все env.
DOC_ID="$DOC_ID" docker exec -i -e DOC_ID="$DOC_ID" rag_api python - <<'PY'
import os
import hashlib
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row
import boto3
from botocore.client import Config

doc_id = int(os.environ["DOC_ID"])

conn = psycopg.connect(
    host=os.environ.get("PG_HOST", "postgres"),
    port=int(os.environ.get("PG_PORT", "5432")),
    user=os.environ.get("PG_USER", "dms"),
    password=os.environ.get("PG_PASSWORD", "dms"),
    dbname=os.environ.get("PG_DB", "dms"),
    row_factory=dict_row,
)

row = conn.execute(
    "SELECT external_id, current_version, title FROM public.documents WHERE doc_id = %s",
    (doc_id,),
).fetchone()
if not row:
    raise SystemExit(f"doc_id={doc_id} не найден в public.documents")

external_id = row["external_id"]
new_version = int(row["current_version"]) + 1
today = datetime.now(timezone.utc).date().isoformat()

# Новая редакция публикуется как Markdown-версия регламента.
content = f"""# {row['title']} (редакция {new_version})

1. Общие положения
1.1. Настоящая редакция вступает в силу с {today}.

2. Ключевые изменения
2.1. Размер суточных при командировке по территории России увеличен до 900 рублей за каждый день пребывания.
2.2. Срок согласования документов сокращён до 7 рабочих дней.

3. Заключительные положения
3.1. Документ демонстрирует применение SCD Type 2 и инкрементальную переиндексацию только одной версии.
"""
data = content.encode("utf-8")
checksum = hashlib.sha256(data).hexdigest()
key = f"raw/{external_id}/v{new_version}.md"

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ.get("MINIO_ENDPOINT", "http://minio:9000"),
    aws_access_key_id=os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
    aws_secret_access_key=os.environ.get("MINIO_SECRET_KEY", "minioadmin"),
    region_name="us-east-1",
    config=Config(signature_version="s3v4"),
)
bucket = os.environ.get("BUCKET_BRONZE", "bronze")
s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType="text/markdown")

with conn:
    conn.execute(
        "UPDATE public.document_versions SET is_current = FALSE WHERE doc_id = %s",
        (doc_id,),
    )
    conn.execute(
        """
        INSERT INTO public.document_versions
            (doc_id, version, object_key, checksum, size_bytes, mime_type, is_current, created_by)
        VALUES (%s, %s, %s, %s, %s, 'text/markdown', TRUE, 'simulate')
        ON CONFLICT (doc_id, version) DO UPDATE
            SET object_key = EXCLUDED.object_key,
                checksum = EXCLUDED.checksum,
                is_current = TRUE
        """,
        (doc_id, new_version, key, checksum, len(data)),
    )
    conn.execute(
        """
        UPDATE public.documents
           SET current_version = %s, checksum = %s, object_key = %s,
               updated_at = now(), updated_by = 'simulate'
         WHERE doc_id = %s
        """,
        (new_version, checksum, key, doc_id),
    )

print(f"OK: doc_id={doc_id} -> v{new_version}, object_key={key}")
conn.close()
PY

echo
echo "==> Жду обработки CDC-события консьюмером (8 c)"
sleep 8

echo
echo "==> История версий документа (демонстрация SCD2)"
curl -fsS "$API_URL/documents/$DOC_ID/history" | python3 -m json.tool || true

echo
echo "==> Проверочный поиск по изменённому документу"
curl -fsS -X POST "$API_URL/search" \
  -H 'Content-Type: application/json' \
  -d '{"query":"Какой теперь размер суточных при командировке?","k":5}' \
  | python3 -m json.tool || true

echo
echo "Готово."
