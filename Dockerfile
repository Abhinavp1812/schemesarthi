# Hugging Face Spaces (Docker SDK) expects the app on port 7860.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Spaces runs as a non-root user without a writable /root, so every cache
    # that would default there has to be redirected or the build fails late.
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface \
    SCHEMESARTHI_DATA=/app/data

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch: the GPU wheels are ~2.5 GB and this never needs one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY eval ./eval
COPY main.py ./

# Bake the embedding model into the image. Downloading it on first request
# would make the first user wait ~45s and would fail entirely on a Space with
# no outbound access at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"

RUN mkdir -p /app/data && chmod -R 777 /app/data /app/.cache

COPY docker-entrypoint.sh /app/
RUN chmod +x /app/docker-entrypoint.sh

EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=10s --start-period=90s \
    CMD curl -fsS http://localhost:7860/health || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
