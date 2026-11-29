"""Оценка качества поиска: Recall@k, MRR, nDCG@k.

Golden set берётся из public.eval_golden (заполняется seed). Если таблица пуста,
пробуем прочитать gold/eval/golden.jsonl из bucket gold.

Ретриверы: dense | bm25 | hybrid | hybrid_rerank.
По каждому ретриверу строка пишется в public.eval_result, в stdout — таблица.

CLI: python -m ragpipe.eval [--k 5]
"""

from __future__ import annotations

import argparse
import json
import math

from . import db, storage
from .config import settings
from .common import get_logger, Hit
from . import retrieval

logger = get_logger(__name__)

RETRIEVERS = ["dense", "bm25", "hybrid", "hybrid_rerank"]


# --------------------------------------------------------------------------- #
# Метрики
# --------------------------------------------------------------------------- #
def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Recall@k = |retrieved[:k] ∩ relevant| / |relevant| (бинарная релевантность)."""
    if not relevant:
        return 0.0
    hits = sum(1 for d in retrieved[:k] if d in relevant)
    return hits / len(relevant)


def mrr(retrieved: list[int], relevant: set[int]) -> float:
    """Mean Reciprocal Rank = 1 / ранг первого релевантного."""
    for i, d in enumerate(retrieved, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """nDCG@k с бинарной релевантностью."""
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, d in enumerate(retrieved[:k], start=1):
        if d in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_n = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------- #
# Golden set
# --------------------------------------------------------------------------- #
def load_golden() -> list[dict]:
    """Прочитать golden set (из БД или из gold-бакета)."""
    rows = db.fetch_all(
        "SELECT question, relevant_docs, relevant_chunks FROM public.eval_golden ORDER BY id"
    )
    if rows:
        return [
            {
                "question": r["question"],
                "relevant_docs": [int(x) for x in (r.get("relevant_docs") or [])],
                "relevant_chunks": list(r.get("relevant_chunks") or []),
            }
            for r in rows
        ]

    logger.info("eval_golden пуста — читаю gold/eval/golden.jsonl")
    try:
        raw = storage.get_object(settings.bucket_gold, storage.gold_key("eval/golden.jsonl"))
        golden = []
        for line in raw.decode("utf-8").splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                obj["relevant_docs"] = [int(x) for x in obj.get("relevant_docs", [])]
                golden.append(obj)
        return golden
    except Exception as exc:  # noqa: BLE001
        logger.error("Не удалось загрузить golden set: %s", exc)
        return []


# --------------------------------------------------------------------------- #
# Прогон ретриверов
# --------------------------------------------------------------------------- #
def retrieve(retriever: str, query: str, k: int) -> list[Hit]:
    """Получить ранжированный список хитов для ретривера."""
    if retriever == "dense":
        return retrieval.dense_only(query, k=k)
    if retriever == "bm25":
        return retrieval.bm25_only(query, k=k)
    if retriever == "hybrid":
        return retrieval.hybrid_search(query, k=k, use_rerank=False).hits
    if retriever == "hybrid_rerank":
        return retrieval.hybrid_search(query, k=k, use_rerank=True).hits
    raise ValueError(f"Неизвестный ретривер: {retriever}")


def evaluate(retriever: str, golden: list[dict], k: int) -> dict:
    """Посчитать метрики ретривера по golden set."""
    recalls, mrrs, ndcgs = [], [], []
    for item in golden:
        relevant = set(item.get("relevant_docs", []))
        try:
            hits = retrieve(retriever, item["question"], k)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ретривер %s: ошибка на запросе '%s': %s",
                           retriever, item["question"], exc)
            hits = []
        # Дедупликация по doc_id с сохранением ранга: в top-k может быть
        # несколько чанков одного документа, иначе recall/nDCG превышают 1.
        docs = list(dict.fromkeys(h.doc_id for h in hits))
        recalls.append(recall_at_k(docs, relevant, k))
        mrrs.append(mrr(docs, relevant))
        ndcgs.append(ndcg_at_k(docs, relevant, k))

    n = len(golden) or 1
    return {
        "retriever": retriever,
        "k": k,
        "recall": sum(recalls) / n,
        "mrr": sum(mrrs) / n,
        "ndcg": sum(ndcgs) / n,
        "n_queries": len(golden),
    }


def save_result(metrics: dict) -> None:
    """Записать метрики в eval_result."""
    with db.connection() as conn:
        conn.execute(
            "INSERT INTO public.eval_result (retriever, k, recall, mrr, ndcg, n_queries, notes) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (metrics["retriever"], metrics["k"], metrics["recall"], metrics["mrr"],
             metrics["ndcg"], metrics["n_queries"], None),
        )


def _print_table(results: list[dict]) -> None:
    """Напечатать таблицу метрик в stdout."""
    header = f"{'retriever':<15}{'k':>4}{'Recall@k':>12}{'MRR':>10}{'nDCG@k':>10}{'queries':>10}"
    print("=" * len(header))
    print(f"Оценка качества поиска (k={results[0]['k'] if results else '-'})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['retriever']:<15}{r['k']:>4}{r['recall']:>12.4f}"
              f"{r['mrr']:>10.4f}{r['ndcg']:>10.4f}{r['n_queries']:>10}")
    print("=" * len(header))


def run_eval(k: int = 5, retrievers: list[str] | None = None) -> list[dict]:
    """Прогнать оценку по всем ретриверам, сохранить и вернуть метрики."""
    golden = load_golden()
    if not golden:
        logger.error("Golden set пуст — оценка невозможна")
        return []

    results = []
    for retriever in (retrievers or RETRIEVERS):
        metrics = evaluate(retriever, golden, k)
        save_result(metrics)
        results.append(metrics)

    _print_table(results)
    return results


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="Оценка качества поиска (Recall/MRR/nDCG)")
    parser.add_argument("--k", type=int, default=5, help="отсечка top-k")
    args = parser.parse_args(argv)

    results = run_eval(k=args.k)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
