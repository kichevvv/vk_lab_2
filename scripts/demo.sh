#!/usr/bin/env bash
# =============================================================================
#  demo.sh — демонстрация сервиса RAG-поиска по регламентам.
#  Поднимает стек (ядро), дожидается готовности, дергает ключевые эндпоинты.
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

API_URL="${RAG_API_URL:-http://localhost:8000}"
ROOT_DIR="$(pwd)"

echo "============================================================"
echo " RAG Doc Search — демонстрация (ПР №2)"
echo " API: $API_URL"
echo "============================================================"

echo
echo "==> 1. Поднимаю стек (ядро: postgres, redpanda, debezium, minio, qdrant, redis, api, batch, cdc)"
docker compose up -d --build

echo
echo "==> 2. Жду готовности API /health"
ready=0
for i in $(seq 1 60); do
  if curl -fsS "$API_URL/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 3
done
if [ "$ready" -ne 1 ]; then
  echo "API не поднялся, показываю логи rag-api:"
  docker compose logs --tail 50 rag-api || true
  exit 1
fi

echo
echo "==> 3. /health"
curl -fsS "$API_URL/health" | python3 -m json.tool

echo
echo "==> 4. Полный бэкфилл корпуса (POST /admin/ingest)"
curl -fsS -X POST "$API_URL/admin/ingest" \
  -H 'Content-Type: application/json' \
  -d '{"mode":"backfill"}' | python3 -m json.tool || true

echo
echo "==> 5. POST /search — «Какой размер суточных при командировке?»"
curl -fsS -X POST "$API_URL/search" \
  -H 'Content-Type: application/json' \
  -d '{"query":"Какой размер суточных при командировке по России?","k":5}' \
  | python3 -m json.tool

echo
echo "==> 6. POST /search с ACL-фильтром (только hr)"
curl -fsS -X POST "$API_URL/search" \
  -H 'Content-Type: application/json' \
  -d '{"query":"Как оформить отпуск?","k":5,"acl_groups":["hr"]}' \
  | python3 -m json.tool

echo
echo "==> 7. POST /answer — ответ с цитатами"
curl -fsS -X POST "$API_URL/answer" \
  -H 'Content-Type: application/json' \
  -d '{"query":"Как часто проводится повторный инструктаж по охране труда?"}' \
  | python3 -m json.tool

echo
echo "==> 8. POST /eval/run — оценка ретривера hybrid_rerank (k=5)"
curl -fsS -X POST "$API_URL/eval/run" \
  -H 'Content-Type: application/json' \
  -d '{"retriever":"hybrid_rerank","k":5}' | python3 -m json.tool || true

echo
echo "==> 9. Запущенные контейнеры"
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'

echo
echo "==> 10. Итоги"
echo "Готово. Открыть:"
echo "  API docs:   $API_URL/docs"
echo "  MinIO:      http://localhost:9001  (minioadmin / minioadmin)"
echo "  Qdrant:     http://localhost:6333/dashboard"
echo
echo "Симуляция изменения документа: ./scripts/simulate_change.sh 5"
