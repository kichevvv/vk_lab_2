"""Структурный чанкинг текста с перекрытием.

Алгоритм:
  1) текст режется на разделы по структурным маркерам (`# ...`, `N. ...`,
     `N.N. ...`, строки в UPPER CASE);
  2) внутри раздела применяется рекурсивный сплит по разделителям
     ``\\n\\n`` -> ``\\n`` -> ``. `` -> ` ` до достижения target_tokens;
  3) между соседними чанками раздела делается перекрытие ~overlap (по умолчанию 15%);
  4) слишком короткие чанки (< min_tokens) склеиваются с предыдущим.

Оценка токенов для русского текста: len(text) / 3.5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .common import get_logger

logger = get_logger(__name__)

# Разделители для рекурсивного сплита (от крупных к мелким)
SEPARATORS = ["\n\n", "\n", ". ", " "]

_RE_MD_HEADER = re.compile(r"^#{1,6}\s+\S")
_RE_NUM_HEADER = re.compile(r"^\d+(\.\d+)*\.\s+\S")
_RE_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass
class Chunk:
    """Фрагмент документа."""

    chunk_no: int
    section: str
    page: int | None
    text: str
    n_tokens: float


def estimate_tokens(text: str, chars_per_token: float = 3.5) -> float:
    """Оценка числа токенов по длине текста (русский текст)."""
    return len(text) / chars_per_token if chars_per_token > 0 else float(len(text))


def chunk_document(
    text: str,
    page_map: list[tuple[int, str]] | None,
    meta: dict[str, Any] | None = None,
    target_tokens: int = 800,
    overlap: float = 0.15,
    min_tokens: int = 50,
    chars_per_token: float = 3.5,
) -> list[Chunk]:
    """Разбить документ на чанки с перекрытием.

    :param text: полный текст документа
    :param page_map: список (номер страницы, текст страницы) для привязки чанков
    :param meta: метаданные (в текущей версии не влияют на разбиение)
    :param target_tokens: целевой размер чанка в токенах
    :param overlap: доля перекрытия между соседними чанками
    :param min_tokens: минимальный размер чанка (иначе склеивается с предыдущим)
    :param chars_per_token: коэффициент перевода символов в токены
    """
    if not text or not text.strip():
        return []

    page_map = page_map or []
    target_chars = max(int(target_tokens * chars_per_token), 200)
    overlap_chars = max(int(target_chars * overlap), 0)
    min_chars = max(int(min_tokens * chars_per_token), 1)

    sections = _split_sections(text)
    chunks: list[Chunk] = []
    chunk_no = 0
    carry_page: int | None = page_map[0][0] if page_map else None

    for section_title, section_text in sections:
        pieces = _split_recursive(section_text, target_chars)
        merged = _merge_with_overlap(pieces, target_chars, overlap_chars)
        for piece in merged:
            piece = piece.strip()
            if not piece:
                continue
            page = _page_for(piece, page_map, carry_page)
            if page is not None:
                carry_page = page
            chunks.append(
                Chunk(
                    chunk_no=chunk_no,
                    section=section_title,
                    page=page,
                    text=piece,
                    n_tokens=estimate_tokens(piece, chars_per_token),
                )
            )
            chunk_no += 1

    chunks = _merge_small(chunks, min_chars)

    # Перенумеровать после склейки
    for i, ch in enumerate(chunks):
        ch.chunk_no = i

    logger.debug("Чанкинг: %d чанков (target=%d ток.)", len(chunks), target_tokens)
    return chunks


# --------------------------------------------------------------------------- #
# Разделы
# --------------------------------------------------------------------------- #
def _is_header(line: str) -> bool:
    """Является ли строка структурным заголовком раздела."""
    s = line.strip()
    if not s:
        return False
    if _RE_MD_HEADER.match(s):
        return True
    if _RE_NUM_HEADER.match(s) and len(s) <= 100:
        # Нумерованный ПУНКТ («1.2. Работник обязан ... трудового договора.») —
        # это обычное предложение, а не заголовок раздела. Заголовки вида
        # «1. Общие положения» точкой не завершаются, поэтому строки с
        # завершающей точкой оставляем как текст (иначе теряется содержимое
        # пунктов и разделы дробятся на пустые тела).
        return not s.endswith(".")
    # UPPER CASE: достаточно букв, короткая, без признаков предложения
    letters = _RE_HAS_LETTER.findall(s)
    if (
        len(letters) >= 3
        and len(s) <= 80
        and s == s.upper()
        and not re.search(r"[.!?]", s)
        and len(letters) / max(len(s), 1) > 0.5
    ):
        return True
    return False


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Разбить текст на разделы по заголовкам.

    Возвращает список (заголовок раздела, текст раздела).
    """
    lines = text.split("\n")
    sections: list[tuple[str, str]] = []
    cur_title = ""
    cur_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(cur_lines).strip()
        if body or cur_title:
            sections.append((cur_title, body))

    for line in lines:
        if _is_header(line):
            flush()
            cur_title = line.strip().lstrip("#").strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    flush()

    # Если заголовков не нашлось — один раздел без названия
    if len(sections) <= 1 and sections and not sections[0][0]:
        return [("", text.strip())]
    result = [(t, b) for t, b in sections if b.strip()]
    # Защита: если после отсечения пустых тел ничего не осталось (например,
    # подряд идут одни заголовки), не теряем текст документа целиком.
    if not result:
        return [("", text.strip())]
    return result


# --------------------------------------------------------------------------- #
# Рекурсивный сплит
# --------------------------------------------------------------------------- #
def _split_recursive(text: str, limit: int, seps: list[str] | None = None) -> list[str]:
    """Рекурсивно разбить текст на куски не длиннее limit символов."""
    seps = list(SEPARATORS) if seps is None else seps
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    sep = next((s for s in seps if s in text), None)
    if sep is None:
        # Жёсткая нарезка по окнам
        return [text[i:i + limit] for i in range(0, len(text), limit)]

    raw = text.split(sep)
    parts: list[str] = []
    for i, piece in enumerate(raw):
        parts.append(piece + sep if i < len(raw) - 1 else piece)
    parts = [p for p in parts if p.strip()]

    rest = seps[seps.index(sep) + 1:]
    out: list[str] = []
    for part in parts:
        if len(part) <= limit:
            out.append(part)
        else:
            out.extend(_split_recursive(part, limit, rest))
    return out


def _merge_with_overlap(pieces: list[str], limit: int, overlap_chars: int) -> list[str]:
    """Склеить мелкие куски в чанки ~limit с перекрытием между соседними."""
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + len(piece) > limit:
            chunks.append(cur.strip())
            tail = cur[-overlap_chars:] if overlap_chars > 0 else ""
            cur = tail + piece
        else:
            cur += piece
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _merge_small(chunks: list[Chunk], min_chars: int) -> list[Chunk]:
    """Склеить чанки короче порога с предыдущим."""
    result: list[Chunk] = []
    for ch in chunks:
        if result and len(ch.text) < min_chars:
            prev = result[-1]
            prev.text = (prev.text + "\n" + ch.text).strip()
            prev.n_tokens = estimate_tokens(prev.text)
        else:
            result.append(ch)
    return result


# --------------------------------------------------------------------------- #
# Привязка к странице
# --------------------------------------------------------------------------- #
def _page_for(fragment: str, page_map: list[tuple[int, str]], default: int | None) -> int | None:
    """Найти номер страницы, содержащей начало фрагмента."""
    if not page_map:
        return default
    snippet = fragment.strip()[:60]
    if snippet:
        for pno, ptext in page_map:
            if snippet and snippet in ptext:
                return pno
    return default
