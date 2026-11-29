# =============================================================================
#  RAG-сервис (ПР №2). Python 3.12 + системные пакеты для PDF/DOCX и OCR.
# =============================================================================
FROM python:3.12-slim

# Системные зависимости:
#   tesseract-ocr + tesseract-ocr-rus — OCR (в т.ч. русский);
#   poppler-utils                     — pdf2image (рендер PDF в картинки);
#   fonts-dejavu-core                 — кириллический TTF для reportlab/скан-картинок;
#   curl                              — healthcheck-утилита.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-rus \
        poppler-utils \
        fonts-dejavu-core \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY ragpipe /app/ragpipe

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "ragpipe.api:app", "--host", "0.0.0.0", "--port", "8000"]
