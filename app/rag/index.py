"""Build and maintain the vector index.

    python -m app.rag.index            # incremental: only what changed
    python -m app.rag.index --rebuild  # from scratch

The index is derived state. Everything needed to rebuild it lives in the
`schemes` table, which is why the weekly sync can re-embed a handful of changed
schemes instead of all 4,800: each chunk stores its scheme's `content_hash`, and
a scheme whose hash is unchanged is skipped without touching the embedding model.

Vectors are written to the `chunks` table in the same SQLite file rather than to
a separate vector database - see `app/rag/store.py` for that decision.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from app import console, db
from app.rag import embed
from app.rag.chunk import chunk_scheme
from app.rag.store import DTYPE, count, get_store

log = logging.getLogger("index")

# Whole schemes per write, never a partial one: resume is driven by the hashes
# already in `chunks`, so a half-written scheme would look indexed on the next
# run and silently lose the rest of its chunks.
WINDOW = 512


def indexed_hashes(conn) -> dict[str, str]:
    """slug -> content_hash for everything currently indexed."""
    rows = conn.execute("SELECT DISTINCT slug, content_hash FROM chunks")
    return {r["slug"]: r["content_hash"] or "" for r in rows}


def build(rebuild: bool = False, limit: int | None = None) -> dict:
    started = time.monotonic()
    db.init_db()

    with db.session() as conn:
        if rebuild:
            conn.execute("DELETE FROM chunks")

        schemes = list(db.iter_schemes_for_indexing(conn))
        hashes = {
            r["slug"]: r["content_hash"]
            for r in conn.execute(
                "SELECT slug, content_hash FROM schemes WHERE retired = 0 AND detail_fetched = 1"
            )
        }
        retired = {r["slug"] for r in conn.execute("SELECT slug FROM schemes WHERE retired = 1")}
        existing = {} if rebuild else indexed_hashes(conn)

    if limit:
        schemes = schemes[:limit]

    stale = [s for s in schemes if existing.get(s.slug) != hashes.get(s.slug, "")]
    dropped = set(existing) & retired

    print(f"{len(schemes)} schemes in DB | {len(existing)} already indexed | "
          f"{len(stale)} to (re)embed | {len(dropped)} retired to drop")

    with db.session() as conn:
        for slug in dropped:
            conn.execute("DELETE FROM chunks WHERE slug = ?", (slug,))

    if not stale:
        get_store().invalidate()
        return {
            "schemes": len(schemes), "reembedded": 0, "chunks": count(),
            "seconds": round(time.monotonic() - started, 1),
        }

    per_scheme = []
    total_chunks = 0
    for scheme in stale:
        scheme_chunks = chunk_scheme(scheme)
        for chunk in scheme_chunks:
            chunk.metadata["content_hash"] = hashes.get(scheme.slug, "")
        per_scheme.append((scheme.slug, scheme_chunks, hashes.get(scheme.slug, "")))
        total_chunks += len(scheme_chunks)

    print(f"embedding {total_chunks} chunks from {len(stale)} schemes...")

    embed_start = time.monotonic()
    done = 0
    window: list = []

    def flush() -> None:
        """Embed and persist one window. Each landed window is durable."""
        if not window:
            return
        vectors = embed.embed_documents([c.text for c, _ in window])
        payload = [
            (
                chunk.id, chunk.slug, chunk.section, chunk.text, content_hash,
                len(vector), np.asarray(vector, dtype=DTYPE).tobytes(),
            )
            for (chunk, content_hash), vector in zip(window, vectors, strict=True)
        ]
        with db.session() as conn:
            # Re-embedding a scheme replaces its chunks wholesale: a shortened
            # eligibility section would otherwise leave orphaned chunks that
            # still match queries and cite text the scheme no longer contains.
            for slug in {row[1] for row in payload}:
                conn.execute("DELETE FROM chunks WHERE slug = ?", (slug,))
            conn.executemany(
                "INSERT OR REPLACE INTO chunks (id, slug, section, text, content_hash, dim, vector)"
                " VALUES (?,?,?,?,?,?,?)",
                payload,
            )
        elapsed = time.monotonic() - embed_start
        rate = done / elapsed if elapsed else 0
        eta = (total_chunks - done) / rate if rate else 0
        print(f"  {done}/{total_chunks} chunks  {rate:.0f}/s  eta {eta / 60:.1f} min", flush=True)
        window.clear()

    for _slug, scheme_chunks, content_hash in per_scheme:
        if window and len(window) + len(scheme_chunks) > WINDOW:
            flush()
        window.extend((chunk, content_hash) for chunk in scheme_chunks)
        done += len(scheme_chunks)
    flush()

    get_store().invalidate()
    stats = {
        "schemes": len(schemes),
        "reembedded": len(stale),
        "chunks": count(),
        "seconds": round(time.monotonic() - started, 1),
    }
    print(f"done: {stats}")
    return stats


def main() -> None:
    console.setup()
    parser = argparse.ArgumentParser(description="Build the vector index from SQLite")
    parser.add_argument("--rebuild", action="store_true", help="wipe and re-embed everything")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    build(rebuild=args.rebuild, limit=args.limit)


if __name__ == "__main__":
    main()
