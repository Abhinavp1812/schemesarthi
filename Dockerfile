# Hugging Face Spaces (Docker SDK). Small image: no PyTorch, because embeddings
# come from Azure - the only heavy thing shipped is data/schemes.db (~95 MB).
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Spaces run the container as uid 1000. SQLite writes a -wal file next to the
# database even when only reading, so the app folder must belong to that user.
COPY --chown=1000:1000 . .
USER 1000

EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
