"""Генерация ответа: Ollama-клиент + extractive-fallback.

Если Ollama доступен (GET /api/tags) — POST /api/generate с моделью LLM_MODEL,
промптом на русском и temperature=0.1. Иначе — extractive fallback: первые
предложения из топовых чанков с пометкой mode="extractive".
"""

from __future__ import annotations

import re

import httpx

from .config import settings
from .common import get_logger, Hit

logger = get_logger(__name__)

PROMPT_TEMPLATE = (
    "Ты — корпоративный ассистент по внутренним регламентам и инструкциям.\n"
    "Отвечай ТОЛЬКО по приведённым фрагментам. Если в них нет ответа — "
    "прямо скажи, что не нашёл ответа в документах.\n"
    "Указывай источники в формате [1], [2], соответствующие номерам фрагментов.\n"
    "Отвечай кратко и по делу, на русском языке.\n\n"
    "Фрагменты:\n{fragments}\n\n"
    "Вопрос: {query}\n\n"
    "Ответ:"
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def ollama_available() -> bool:
    """Проверка доступности Ollama (GET /api/tags)."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{settings.ollama_url.rstrip('/')}/api/tags")
        return resp.status_code == 200
    except Exception as exc:  # noqa: BLE001
        logger.debug("Ollama недоступен: %s", exc)
        return False


def _citations(hits: list[Hit]) -> list[dict]:
    """Собрать список цитат (источников) из хитов."""
    out: list[dict] = []
    for i, hit in enumerate(hits, start=1):
        out.append(
            {
                "n": i,
                "chunk_id": hit.chunk_id,
                "doc_id": hit.doc_id,
                "title": hit.title,
                "section": hit.section,
                "page": hit.page,
            }
        )
    return out


def _build_fragments(hits: list[Hit]) -> str:
    """Собрать текст фрагментов с нумерацией [n]."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        header = f"[{i}] {hit.title}"
        if hit.section:
            header += f" — {hit.section}"
        blocks.append(f"{header}\n{hit.text}")
    return "\n\n".join(blocks)


def answer(query: str, hits: list[Hit]) -> dict:
    """Сформировать ответ по найденным фрагментам."""
    if not hits:
        return {
            "answer": "Не нашёл ответа в доступных документах.",
            "mode": "no_hits",
            "citations": [],
            "no_answer": True,
        }

    citations = _citations(hits)

    if ollama_available():
        try:
            text = _ollama_generate(query, hits)
            if text.strip():
                return {
                    "answer": text.strip(),
                    "mode": "llm",
                    "citations": citations,
                    "no_answer": False,
                }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ollama generate не удался, extractive-fallback: %s", exc)

    return _extractive(query, hits, citations)


def _ollama_generate(query: str, hits: list[Hit]) -> str:
    """Запрос к Ollama /api/generate (stream=false)."""
    prompt = PROMPT_TEMPLATE.format(fragments=_build_fragments(hits), query=query)
    payload = {
        "model": settings.llm_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{settings.ollama_url.rstrip('/')}/api/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data.get("response", "")


def _extractive(query: str, hits: list[Hit], citations: list[dict]) -> dict:
    """Извлечь первые 2-3 предложения из топовых чанков."""
    parts: list[str] = []
    used = 0
    for i, hit in enumerate(hits[:3], start=1):
        sentences = [s.strip() for s in _SENT_SPLIT.split(hit.text or "") if s.strip()]
        snippet = " ".join(sentences[:3]).strip()
        if not snippet:
            snippet = (hit.text or "").strip()[:300]
        if snippet:
            parts.append(f"{snippet} [{i}]")
            used += 1
    if not parts:
        return {
            "answer": "Не нашёл ответа в доступных документах.",
            "mode": "extractive",
            "citations": citations,
            "no_answer": True,
        }
    text = " ".join(parts)
    return {
        "answer": f"(Extractive-режим, LLM недоступен) {text}",
        "mode": "extractive",
        "citations": citations[:used],
        "no_answer": False,
    }
