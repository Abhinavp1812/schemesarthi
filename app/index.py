"""Phase 4a - build the search indexes.  Run:

    venv/Scripts/python -m app.index            # embed what isn't embedded yet
    venv/Scripts/python -m app.index --rebuild  # throw away and redo everything

Two indexes, both inside the same SQLite file:

1. KEYWORD index (FTS5, BM25)  - finds exact words: "PMAY", "Kisan", "ladli".
   Built into SQLite, so no extra software.
2. MEANING index (vectors)     - finds paraphrases: "money for girl's college"
   matches "scholarship for female students" even with no shared words.

Each scheme is split into up to 3 CHUNKS: overview / eligibility / benefits.
Why split? A vector for a whole 3-page scheme is a blurry average. A vector for
"just the eligibility paragraph" is sharp, so "widow above 60" matches it well.
"""

import argparse
import json

import numpy as np

from app import db, llm

MAX_CHARS = 1500       # ~350 tokens: long enough for a section, short enough to stay focused
EMBED_BATCH = 100      # texts per embedding request

INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id       INTEGER PRIMARY KEY,
    slug     TEXT NOT NULL,
    section  TEXT NOT NULL,     -- overview / eligibility / benefits
    text     TEXT NOT NULL,
    vector   BLOB               -- 512 float32 numbers; NULL until embedded
);
CREATE INDEX IF NOT EXISTS idx_chunks_slug ON chunks(slug);

-- FTS5 = SQLite's built-in full-text search. bm25() ranks matches.
CREATE VIRTUAL TABLE IF NOT EXISTS schemes_fts USING fts5(
    slug UNINDEXED, name, body, tokenize = 'porter unicode61'
);
"""


def _cut(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rsplit(" ", 1)[0]


def chunks_for(row) -> list[tuple[str, str]]:
    """One scheme row -> [(section, text), ...]. Every chunk starts with the
    scheme name so the vector always knows WHICH scheme it is about."""
    head = row["name"] + (f" ({row['short_title']})" if row["short_title"] else "")
    where = row["state"] or "All India (Central)"
    tags = ", ".join(json.loads(row["tags"] or "[]"))
    cats = ", ".join(json.loads(row["categories"] or "[]"))

    out = [("overview", _cut(
        f"{head}\nState: {where}\nMinistry: {row['ministry'] or ''}\n"
        f"Category: {cats}\nTags: {tags}\n{row['brief_description'] or ''}\n"
        f"{row['detailed_description'] or ''}"))]
    if row["eligibility_text"]:
        out.append(("eligibility", _cut(f"{head} - who can apply:\n{row['eligibility_text']}")))
    if row["benefits"]:
        out.append(("benefits", _cut(f"{head} - benefits:\n{row['benefits']}")))
    return out


def build(rebuild: bool = False) -> None:
    db.init_db()
    with db.session() as conn:
        conn.executescript(INDEX_SCHEMA)
        if rebuild:
            conn.execute("DELETE FROM chunks")

        # 1) chunks for live schemes that don't have any: new schemes, plus
        #    schemes whose text changed (db.save_detail deleted their old chunks)
        conn.execute("DELETE FROM chunks WHERE slug IN (SELECT slug FROM schemes WHERE retired=1)")
        rows = conn.execute(
            "SELECT * FROM schemes WHERE retired=0 AND slug NOT IN (SELECT DISTINCT slug FROM chunks)"
        ).fetchall()
        for row in rows:
            for section, text in chunks_for(row):
                conn.execute("INSERT INTO chunks (slug, section, text) VALUES (?, ?, ?)",
                             (row["slug"], section, text))
        print(f"chunked {len(rows)} new schemes")

        # 2) keyword index: cheap, so always rebuilt from scratch
        conn.execute("DELETE FROM schemes_fts")
        conn.execute("""
            INSERT INTO schemes_fts (slug, name, body)
            SELECT s.slug, s.name || ' ' || COALESCE(s.short_title, ''),
                   COALESCE(s.brief_description, '') || ' ' || COALESCE(s.tags, '') || ' ' ||
                   COALESCE(s.eligibility_text, '') || ' ' || COALESCE(s.benefits, '')
            FROM schemes s WHERE s.retired = 0""")
        print("keyword index rebuilt")

    # 3) vectors for chunks that don't have one (resumable: a crash keeps
    #    everything already embedded)
    with db.session() as conn:
        todo = conn.execute("SELECT id, text FROM chunks WHERE vector IS NULL").fetchall()
    print(f"embedding {len(todo)} chunks...")
    for i in range(0, len(todo), EMBED_BATCH):
        batch = todo[i:i + EMBED_BATCH]
        vectors = llm.embed([r["text"] for r in batch])
        with db.session() as conn:
            for r, v in zip(batch, vectors):
                arr = np.asarray(v, dtype=np.float32)
                arr /= np.linalg.norm(arr)   # length 1 -> dot product == cosine similarity
                conn.execute("UPDATE chunks SET vector=? WHERE id=?", (arr.tobytes(), r["id"]))
        print(f"\r  {min(i + EMBED_BATCH, len(todo))}/{len(todo)}", end="", flush=True)
    print("\ndone")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    build(p.parse_args().rebuild)
