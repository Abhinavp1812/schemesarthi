"""SQLite: the single source of truth.

Why SQLite and not Postgres / a vector DB?
  * ~4,800 schemes is tiny. One file, zero servers, trivially deployable.
  * Later phases add full-text search (FTS5, built into SQLite) and the
    embedding vectors to this SAME file, so there is one thing to back up and
    nothing to keep in sync.

Tables (Phase 2-3):
  schemes        one row per scheme: names, state, full text, age window
  scheme_facets  (slug, identifier, value) rows recovered by facet inversion,
                 e.g. ("pm-kisan", "occupation", "Farmer")
"""

import hashlib
import json
import sqlite3
from contextlib import contextmanager

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS schemes (
    slug                 TEXT PRIMARY KEY,   -- the scheme's id in URLs, e.g. "pm-kisan"
    name                 TEXT NOT NULL,
    short_title          TEXT,
    level                TEXT,               -- "Central" or "State"
    state                TEXT,               -- NULL for central schemes
    ministry             TEXT,
    categories           TEXT,               -- JSON list
    tags                 TEXT,               -- JSON list
    brief_description    TEXT,
    -- filled by the detail pass (NULL until then)
    detailed_description TEXT,
    benefits             TEXT,
    eligibility_text     TEXT,
    exclusions           TEXT,
    application_process  TEXT,
    has_detail           INTEGER NOT NULL DEFAULT 0,  -- 1 = detail fetched OK
    no_detail_upstream   INTEGER NOT NULL DEFAULT 0,  -- 1 = portal serves no detail doc
    -- filled by the age/disability pass
    age_min              INTEGER,
    age_max              INTEGER,
    disability_pct_min   INTEGER,
    fetched_at           TEXT,
    content_hash         TEXT,               -- fingerprint of the text; changes => re-embed
    retired              INTEGER NOT NULL DEFAULT 0  -- 1 = no longer listed on the portal
);

CREATE TABLE IF NOT EXISTS scheme_facets (
    slug        TEXT NOT NULL,
    identifier  TEXT NOT NULL,   -- facet name, e.g. "gender", "beneficiaryState"
    value       TEXT NOT NULL,   -- facet value, e.g. "Female", "Bihar"
    PRIMARY KEY (slug, identifier, value)
);
CREATE INDEX IF NOT EXISTS idx_facets_lookup ON scheme_facets(identifier, value);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts: row["name"]
    conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
    return conn


@contextmanager
def session():
    """`with db.session() as conn:` -> commits on success, rolls back on error."""
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with session() as conn:
        conn.executescript(SCHEMA)
        # Columns added after the first crawl. ALTER fails if they already
        # exist, which is exactly the "already migrated" case.
        for column in ("content_hash TEXT", "retired INTEGER NOT NULL DEFAULT 0"):
            try:
                conn.execute(f"ALTER TABLE schemes ADD COLUMN {column}")
            except sqlite3.OperationalError:
                pass
        # Backfill fingerprints for text fetched before hashing existed, so the
        # first weekly sync doesn't mistake every scheme for "changed".
        rows = conn.execute("SELECT * FROM schemes WHERE has_detail=1 AND content_hash IS NULL").fetchall()
        conn.executemany("UPDATE schemes SET content_hash=? WHERE slug=?",
                         [(content_hash(dict(r)), r["slug"]) for r in rows])


# --- writes ---------------------------------------------------------------

def upsert_summary(conn, s: dict) -> None:
    """Insert a scheme from the catalogue, or refresh its catalogue fields.

    Never touches the detail columns, so re-running the catalogue pass doesn't
    wipe the long text we already fetched.
    """
    conn.execute(
        """INSERT INTO schemes (slug, name, short_title, level, state, ministry,
                                categories, tags, brief_description)
           VALUES (:slug, :name, :short_title, :level, :state, :ministry,
                   :categories, :tags, :brief_description)
           ON CONFLICT(slug) DO UPDATE SET
               name=excluded.name, short_title=excluded.short_title,
               level=excluded.level, state=excluded.state, ministry=excluded.ministry,
               categories=excluded.categories, tags=excluded.tags,
               brief_description=excluded.brief_description""",
        {**s, "categories": json.dumps(s["categories"]), "tags": json.dumps(s["tags"])},
    )


def content_hash(d: dict) -> str:
    """Fingerprint of what a citizen would care about. Deliberately NOT the fetch
    time, so re-crawling identical text produces the identical hash."""
    keys = ("detailed_description", "benefits", "eligibility_text", "exclusions")
    return hashlib.sha256(json.dumps([d.get(k) for k in keys]).encode()).hexdigest()[:16]


def save_detail(conn, slug: str, d: dict) -> str:
    """Store the text. Returns "added", "updated" or "unchanged".

    On "updated" the scheme's chunks are deleted, so the next `app.index` run
    re-chunks and re-embeds ONLY this scheme. Unchanged text costs nothing.
    """
    new_hash = content_hash(d)
    old = conn.execute("SELECT content_hash, has_detail FROM schemes WHERE slug=?", (slug,)).fetchone()
    outcome = ("added" if not old or not old["has_detail"]
               else "unchanged" if old["content_hash"] == new_hash else "updated")
    conn.execute(
        """UPDATE schemes SET detailed_description=:detailed_description,
               benefits=:benefits, eligibility_text=:eligibility_text,
               exclusions=:exclusions, application_process=:application_process,
               has_detail=1, no_detail_upstream=0, retired=0, content_hash=:hash,
               fetched_at=datetime('now')
           WHERE slug=:slug""",
        {**d, "slug": slug, "hash": new_hash},
    )
    if outcome == "updated":
        try:
            conn.execute("DELETE FROM chunks WHERE slug=?", (slug,))
        except sqlite3.OperationalError:
            pass   # no index built yet
    return outcome


def mark_retired(conn, live_slugs: set[str]) -> int:
    """Schemes the portal no longer lists are hidden from search, not deleted:
    if one comes back, the next crawl revives it (save_detail sets retired=0)."""
    rows = conn.execute("SELECT slug FROM schemes WHERE retired=0").fetchall()
    gone = [r["slug"] for r in rows if r["slug"] not in live_slugs]
    conn.executemany("UPDATE schemes SET retired=1 WHERE slug=?", [(s,) for s in gone])
    conn.executemany("UPDATE schemes SET retired=0 WHERE slug=?", [(s,) for s in live_slugs])
    return len(gone)


def mark_no_detail(conn, slug: str) -> None:
    conn.execute("UPDATE schemes SET no_detail_upstream=1 WHERE slug=?", (slug,))


def replace_facets(conn, rows: list[tuple[str, str, str]]) -> int:
    """Swap the whole facet table in one go (inside the caller's transaction)."""
    conn.execute("DELETE FROM scheme_facets")
    conn.executemany("INSERT OR IGNORE INTO scheme_facets VALUES (?, ?, ?)", rows)
    return conn.execute("SELECT COUNT(*) FROM scheme_facets").fetchone()[0]


# --- reads ----------------------------------------------------------------

def slugs_needing_detail(conn, refresh: bool = False) -> list[str]:
    """Schemes to fetch. Normally only those without text (that makes the crawl
    resumable); with refresh=True every live scheme, for the weekly sync."""
    sql = ("SELECT slug FROM schemes WHERE retired=0" if refresh else
           "SELECT slug FROM schemes WHERE has_detail=0 AND no_detail_upstream=0 AND retired=0")
    return [r["slug"] for r in conn.execute(sql)]


def counts(conn) -> dict:
    one = lambda sql: conn.execute(sql).fetchone()[0]
    return {
        "schemes": one("SELECT COUNT(*) FROM schemes WHERE retired=0"),
        "retired": one("SELECT COUNT(*) FROM schemes WHERE retired=1"),
        "with_detail": one("SELECT COUNT(*) FROM schemes WHERE has_detail=1"),
        "no_detail_upstream": one("SELECT COUNT(*) FROM schemes WHERE no_detail_upstream=1"),
        "facet_rows": one("SELECT COUNT(*) FROM scheme_facets"),
        "schemes_with_facets": one("SELECT COUNT(DISTINCT slug) FROM scheme_facets"),
        "with_age_limit": one(
            "SELECT COUNT(*) FROM schemes WHERE age_min IS NOT NULL OR age_max IS NOT NULL"),
    }
