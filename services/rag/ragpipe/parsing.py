"""Извлечение текста из документов: PDF / DOCX / MD / TXT + OCR-ветка.

Логика:
  * PDF — pypdf; если текста меньше 100 символов на страницу, документ считаем
    «сканированным» и запускаем OCR (pdf2image + tesseract);
  * DOCX — python-docx (страницы аппроксимируются);
  * MD/TXT — читаются как есть;
  * на битых файлах бросаем ParseError — вызывающий код пишет в ingest_error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from .common import get_logger

logger = get_logger(__name__)

# Порог «текстовости» PDF: символов на страницу
MIN_CHARS_PER_PAGE = 100
# Аппроксимация объёма одной «страницы» DOCX/TXT в символах
CHARS_PER_PAGE = 3000
OCR_LANGS = "rus+eng"
OCR_DPI = 200


class ParseError(Exception):
    """Ошибка извлечения текста (битый/неподдерживаемый файл)."""


@dataclass
class ParsedDoc:
    """Результат парсинга документа."""

    text: str = ""
    pages: int = 0
    used_ocr: bool = False
    page_map: list[tuple[int, str]] = field(default_factory=list)

    def is_empty(self) -> bool:
        """Пустой ли извлечённый текст."""
        return len(self.text.strip()) == 0


# --------------------------------------------------------------------------- #
# Диспетчер
# --------------------------------------------------------------------------- #
def parse_document(path: Path, mime: str | None = None) -> ParsedDoc:
    """Извлечь текст из файла, выбрав парсер по расширению/mime."""
    path = Path(path)
    if not path.exists():
        raise ParseError(f"Файл не найден: {path}")

    suffix = path.suffix.lower()
    mime = (mime or "").lower()

    try:
        if suffix == ".pdf" or "pdf" in mime:
            return _parse_pdf(path)
        if suffix == ".docx" or "wordprocessingml" in mime or "docx" in mime:
            return _parse_docx(path)
        if suffix in (".md", ".markdown", ".txt") or mime.startswith("text/"):
            return _parse_text(path)
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Ошибка парсинга {path.name}: {exc}") from exc

    raise ParseError(f"Неподдерживаемый формат файла: {path.name} (mime={mime})")


# --------------------------------------------------------------------------- #
# PDF (+OCR)
# --------------------------------------------------------------------------- #
def _parse_pdf(path: Path) -> ParsedDoc:
    """Извлечь текст из PDF; при нехватке текста — OCR."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Не удалось открыть PDF: {exc}") from exc

    pages = len(reader.pages)
    page_map: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Страница %d PDF не распарсилась: %s", i, exc)
            txt = ""
        page_map.append((i, txt))

    total_chars = sum(len(t) for _, t in page_map)
    threshold = MIN_CHARS_PER_PAGE * max(pages, 1)

    if total_chars >= threshold:
        text = "\n\n".join(t for _, t in page_map)
        return ParsedDoc(text=text, pages=pages, used_ocr=False, page_map=page_map)

    # Похоже на скан — пробуем OCR (может быть недоступен: тогда не падаем).
    logger.info("PDF %s выглядит как скан (%d симв. на %d стр.), запускаю OCR",
                path.name, total_chars, pages)
    ocr_map = _ocr_pdf(path)
    if not ocr_map:
        # OCR не сработал — возвращаем пустой текст (не падаем).
        return ParsedDoc(text="", pages=pages, used_ocr=True, page_map=page_map)

    text = "\n\n".join(t for _, t in ocr_map)
    return ParsedDoc(text=text, pages=len(ocr_map), used_ocr=True, page_map=ocr_map)


def _ocr_pdf(path: Path) -> list[tuple[int, str]]:
    """OCR-ветка. Ошибки (нет tesseract/poppler) логируем и глотаем."""
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except Exception as exc:  # noqa: BLE001
        logger.warning("OCR недоступен (нет pytesseract/pdf2image): %s", exc)
        return []

    try:
        images = convert_from_path(str(path), dpi=OCR_DPI)
    except Exception as exc:  # noqa: BLE001
        logger.warning("OCR недоступен (poppler/pdf2image: %s)", exc)
        return []

    result: list[tuple[int, str]] = []
    for i, image in enumerate(images, start=1):
        try:
            txt = pytesseract.image_to_string(image, lang=OCR_LANGS)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OCR страницы %d не удался (tesseract: %s)", i, exc)
            txt = ""
        result.append((i, txt or ""))
    return result


# --------------------------------------------------------------------------- #
# DOCX
# --------------------------------------------------------------------------- #
def _parse_docx(path: Path) -> ParsedDoc:
    """Извлечь текст из DOCX (параграфы склеиваются; страницы — приблизительно)."""
    from docx import Document as DocxDocument

    try:
        doc = DocxDocument(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Не удалось открыть DOCX: {exc}") from exc

    paragraphs = [p.text.strip() for p in doc.paragraphs]
    paragraphs = [p for p in paragraphs if p]

    # Таблицы тоже содержат полезный текст
    for table in getattr(doc, "tables", []):
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    full_text = "\n".join(paragraphs)
    pages = max(1, math.ceil(len(full_text) / CHARS_PER_PAGE))

    # Раскладываем параграфы по «страницам» по накопленной длине.
    page_map: list[tuple[int, str]] = []
    current: list[str] = []
    acc = 0
    pno = 1
    for para in paragraphs:
        current.append(para)
        acc += len(para) + 1
        if acc >= CHARS_PER_PAGE:
            page_map.append((pno, "\n".join(current)))
            pno += 1
            current = []
            acc = 0
    if current:
        page_map.append((pno, "\n".join(current)))
    if not page_map:
        page_map = [(1, "")]

    return ParsedDoc(text=full_text, pages=max(pages, len(page_map)),
                     used_ocr=False, page_map=page_map)


# --------------------------------------------------------------------------- #
# TXT / Markdown
# --------------------------------------------------------------------------- #
def _parse_text(path: Path) -> ParsedDoc:
    """Прочитать md/txt как обычный текст (UTF-8, устойчиво к ошибкам)."""
    try:
        raw = path.read_bytes()
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Не удалось прочитать файл: {exc}") from exc

    for enc in ("utf-8", "utf-8-sig", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")

    return ParsedDoc(text=text, pages=1, used_ocr=False, page_map=[(1, text)])
