#!/usr/bin/env bash
set -euo pipefail

# The database and vector index are derived data and are not baked into the
# image (39 MB of SQLite plus embeddings). Two ways to supply them:
#
#   1. Mount or commit a prebuilt data/ directory - instant start, recommended.
#   2. Let this script bootstrap on first boot - no setup, but the crawl plus
#      embedding takes roughly 30 minutes before the app is useful.
#
# BOOTSTRAP_LIMIT caps the crawl for a quick demo deploy; unset it for the full
# ~4,800-scheme catalogue.

DATA_DIR="${SCHEMESARTHI_DATA:-/app/data}"

if [ ! -f "$DATA_DIR/schemes.db" ]; then
  echo "No database found at $DATA_DIR - bootstrapping."
  if [ -n "${BOOTSTRAP_LIMIT:-}" ]; then
    python -m app.ingest.crawl --limit "$BOOTSTRAP_LIMIT"
  else
    python -m app.ingest.crawl --full
  fi
  python -m app.rag.index --rebuild
else
  echo "Using existing database at $DATA_DIR."
  # Cheap no-op when nothing changed; picks up any scheme whose text moved.
  python -m app.rag.index || echo "index refresh failed; serving existing index"
fi

exec uvicorn app.api:app --host 0.0.0.0 --port "${PORT:-7860}"
