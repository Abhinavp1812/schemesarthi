"""SQLite: the single source of truth.

Design rule #2 of this project: the vector index is derived and disposable, the
scheme data is not. Everything the system knows about a scheme - text, recovered
facets, content hash, sync history - lives here, and `rag/index.py` can rebuild
the index from it at any time.

The schema carries four things worth calling out:
  * `content_hash`   - drives change detection so the weekly sync only re-embeds
                       what actually changed.
  * `scheme_facets`  - the recovered structured eligibility (see app/facets.py).
  * `schemes_fts`    - an FTS5 mirror giving us BM25 for the lexical half of
                       hybrid retrieval, with no extra dependency.
  * `chunks`         - the vectors themselves (see app/rag/store.py for why they
                       live here rather than in a vector database).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app import config
from app.models import Scheme, SchemeSummary, SyncReport

SCHEMA = """
CREATE TABLE IF NOT EXISTS schemes (
    slug                 TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    short_title          TEXT,
    level                TEXT,
    state                TEXT,
    ministry             TEXT,
    categories           TEXT DEFAULT '[]',
    tags                 TEXT DEFAULT '[]',
    brief_description    TEXT,
    detailed_description TEXT,
    benefits             TEXT,
    eligibility_text     TEXT,
    exclusions           TEXT,
    application_process  TEXT,
    documents_required   TEXT,
    refs                 TEXT DEFAULT '[]',
    benefit_type         TEXT,
    dbt_scheme           INTEGER,
    target_beneficiaries TEXT DEFAULT '[]',
    age_min              INTEGER,
    age_max              INTEGER,
    age_min_observed     INTEGER,
    age_max_observed     INTEGER,
    disability_pct_min   INTEGER,
    content_hash         TEXT,
    detail_fetched       INTEGER DEFAULT 0,
    retired              INTEGER DEFAULT 0,
    first_seen           TEXT,
    fetched_at           TEXT
);

CREATE TABLE IF NOT EXISTS scheme_facets (
    slug       TEXT NOT NULL,
    identifier TEXT NOT NULL,
    value      TEXT NOT NULL,
    PRIMARY KEY (slug, identifier, value)
);
CREATE INDEX IF NOT EXISTS idx_facets_lookup ON scheme_facets(identifier, value);
CREATE INDEX IF NOT EXISTS idx_facets_slug   ON scheme_facets(slug);

CREATE TABLE IF NOT EXISTS scheme_ages (
    slug TEXT NOT NULL,
    age  INTEGER NOT NULL,
    PRIMARY KEY (slug, age)
);

CREATE TABLE IF NOT EXISTS sync_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT,
    finished_at  TEXT,
    added        INTEGER DEFAULT 0,
    updated      INTEGER DEFAULT 0,
    unchanged    INTEGER DEFAULT 0,
    retired      INTEGER DEFAULT 0,
    failed       INTEGER DEFAULT 0,
    total_seen   INTEGER DEFAULT 0,
    notes        TEXT DEFAULT '[]'
);

-- The vector index. Kept in the same file as everything else so there is one
-- source of truth and one thing to back up; see app/rag/store.py for why this
-- is an exact numpy scan rather than an ANN index.
CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    slug         TEXT NOT NULL,
    section      TEXT,
    text         TEXT,
    content_hash TEXT,
    dim          INTEGER,
    vector       BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_slug ON chunks(slug);

CREATE VIRTUAL TABLE IF NOT EXISTS schemes_fts USING fts5(
    slug UNINDEXED, name, short_title, brief_description, tags,
    eligibility_text, benefits, tokenize = 'porter unicode61'
);
"""

_JSON_COLUMNS = {"categories", "tags", "refs", "target_beneficiaries"}


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    # Resolved per call rather than bound as a default argument, so tests (and
    # anything setting SCHEMESARTHI_DATA late) can point at another database.
    path = path if path is not None else config.DB_PATH
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def session(path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | str | None = None) -> None:
    with session(path) as conn:
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------------
# Change detection
# --------------------------------------------------------------------------

def compute_content_hash(scheme: Scheme) -> str:
    """Hash only the fields a citizen would care about.

    Deliberately excludes `fetched_at` and any server-side ordering noise, so a
    re-crawl that returns identical content produces an identical hash and the
    weekly sync does no embedding work at all.
    """
    payload = {
        "name": scheme.name,
        "level": scheme.level,
        "state": scheme.state,
        "ministry": scheme.ministry,
        "categories": sorted(scheme.categories),
        "tags": sorted(scheme.tags),
        "brief_description": scheme.brief_description,
        "detailed_description": scheme.detailed_description,
        "benefits": scheme.benefits,
        "eligibility_text": scheme.eligibility_text,
        "exclusions": scheme.exclusions,
        "application_process": scheme.application_process,
        "documents_required": scheme.documents_required,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------

def upsert_summaries(conn: sqlite3.Connection, summaries: Iterable[SchemeSummary]) -> int:
    """Insert search-result rows. Never clobbers detail text already fetched."""
    now = datetime.now(UTC).isoformat()
    rows = 0
    for s in summaries:
        conn.execute(
            """
            INSERT INTO schemes (slug, name, short_title, level, state, ministry,
                                 categories, tags, brief_description, first_seen, retired)
            VALUES (?,?,?,?,?,?,?,?,?,?,0)
            ON CONFLICT(slug) DO UPDATE SET
                name = excluded.name,
                short_title = excluded.short_title,
                level = excluded.level,
                state = excluded.state,
                ministry = excluded.ministry,
                categories = excluded.categories,
                tags = excluded.tags,
                brief_description = excluded.brief_description,
                retired = 0
            """,
            (
                s.slug, s.name, s.short_title, s.level, s.state, s.ministry,
                json.dumps(s.categories), json.dumps(s.tags), s.brief_description, now,
            ),
        )
        rows += 1
    return rows


def upsert_detail(conn: sqlite3.Connection, scheme: Scheme) -> str:
    """Write the hydrated scheme. Returns 'added' | 'updated' | 'unchanged'."""
    new_hash = compute_content_hash(scheme)
    prev = conn.execute(
        "SELECT content_hash, detail_fetched, retired FROM schemes WHERE slug = ?", (scheme.slug,)
    ).fetchone()

    # `retired` is part of the condition on purpose: a scheme that vanished from
    # the portal and later came back has unchanged content, so a hash-only check
    # would short-circuit and leave it retired forever - invisible to search
    # despite being live again.
    if prev and prev["detail_fetched"] and prev["content_hash"] == new_hash and not prev["retired"]:
        return "unchanged"
    outcome = "updated" if (prev and prev["detail_fetched"]) else "added"

    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO schemes (slug, name, short_title, level, state, ministry, categories, tags,
                             brief_description, detailed_description, benefits, eligibility_text,
                             exclusions, application_process, documents_required, refs,
                             benefit_type, dbt_scheme, target_beneficiaries, content_hash,
                             detail_fetched, retired, first_seen, fetched_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,0,?,?)
        ON CONFLICT(slug) DO UPDATE SET
            name=excluded.name, short_title=excluded.short_title, level=excluded.level,
            state=excluded.state, ministry=excluded.ministry, categories=excluded.categories,
            tags=excluded.tags, brief_description=excluded.brief_description,
            detailed_description=excluded.detailed_description, benefits=excluded.benefits,
            eligibility_text=excluded.eligibility_text, exclusions=excluded.exclusions,
            application_process=excluded.application_process,
            documents_required=excluded.documents_required, refs=excluded.refs,
            benefit_type=excluded.benefit_type, dbt_scheme=excluded.dbt_scheme,
            target_beneficiaries=excluded.target_beneficiaries,
            content_hash=excluded.content_hash, detail_fetched=1, retired=0,
            fetched_at=excluded.fetched_at
        """,
        (
            scheme.slug, scheme.name, scheme.short_title, scheme.level, scheme.state,
            scheme.ministry, json.dumps(scheme.categories), json.dumps(scheme.tags),
            scheme.brief_description, scheme.detailed_description, scheme.benefits,
            scheme.eligibility_text, scheme.exclusions, scheme.application_process,
            scheme.documents_required, json.dumps(scheme.references), scheme.benefit_type,
            int(scheme.dbt_scheme) if scheme.dbt_scheme is not None else None,
            json.dumps(scheme.target_beneficiaries), new_hash, now, now,
        ),
    )
    _reindex_fts(conn, scheme)
    return outcome


def _reindex_fts(conn: sqlite3.Connection, scheme: Scheme) -> None:
    conn.execute("DELETE FROM schemes_fts WHERE slug = ?", (scheme.slug,))
    conn.execute(
        "INSERT INTO schemes_fts (slug, name, short_title, brief_description, tags,"
        " eligibility_text, benefits) VALUES (?,?,?,?,?,?,?)",
        (
            scheme.slug, scheme.name, scheme.short_title or "", scheme.brief_description or "",
            " ".join(scheme.tags), (scheme.eligibility_text or "")[:4000],
            (scheme.benefits or "")[:2000],
        ),
    )


def replace_facets(conn: sqlite3.Connection, rows: Iterable[tuple[str, str, str]]) -> int:
    rows = list(rows)
    conn.execute("DELETE FROM scheme_facets")
    conn.executemany(
        "INSERT OR IGNORE INTO scheme_facets (slug, identifier, value) VALUES (?,?,?)", rows
    )
    return len(rows)


def replace_ages(conn: sqlite3.Connection, rows: Iterable[tuple[str, int]]) -> int:
    rows = list(rows)
    conn.execute("DELETE FROM scheme_ages")
    conn.executemany("INSERT OR IGNORE INTO scheme_ages (slug, age) VALUES (?,?)", rows)
    return len(rows)


def set_age_window(
    conn: sqlite3.Connection, slug: str,
    age_min: int | None, age_max: int | None,
    observed_min: int | None, observed_max: int | None,
) -> None:
    conn.execute(
        "UPDATE schemes SET age_min=?, age_max=?, age_min_observed=?, age_max_observed=?"
        " WHERE slug=?",
        (age_min, age_max, observed_min, observed_max, slug),
    )


def set_disability_min(conn: sqlite3.Connection, slug: str, pct: int | None) -> None:
    conn.execute("UPDATE schemes SET disability_pct_min=? WHERE slug=?", (pct, slug))


def mark_retired(conn: sqlite3.Connection, live_slugs: set[str]) -> int:
    """Anything we have but the portal no longer lists is retired, not deleted."""
    existing = {r["slug"] for r in conn.execute("SELECT slug FROM schemes WHERE retired = 0")}
    gone = existing - live_slugs
    for slug in gone:
        conn.execute("UPDATE schemes SET retired = 1 WHERE slug = ?", (slug,))
    return len(gone)


def record_sync(conn: sqlite3.Connection, report: SyncReport) -> None:
    conn.execute(
        "INSERT INTO sync_runs (started_at, finished_at, added, updated, unchanged,"
        " retired, failed, total_seen, notes) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            report.started_at.isoformat(),
            report.finished_at.isoformat() if report.finished_at else None,
            report.added, report.updated, report.unchanged, report.retired,
            report.failed, report.total_seen, json.dumps(report.notes),
        ),
    )


# --------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------

def _row_to_scheme(row: sqlite3.Row) -> Scheme:
    data = dict(row)
    for col in _JSON_COLUMNS:
        if col in data:
            try:
                data[col] = json.loads(data[col] or "[]")
            except (TypeError, json.JSONDecodeError):
                data[col] = []
    data["references"] = data.pop("refs", [])
    if isinstance(data.get("dbt_scheme"), int):
        data["dbt_scheme"] = bool(data["dbt_scheme"])
    data.pop("detail_fetched", None)
    data.pop("retired", None)
    data.pop("first_seen", None)
    data.pop("age_min", None)
    data.pop("age_max", None)
    data.pop("age_min_observed", None)
    data.pop("age_max_observed", None)
    data.pop("disability_pct_min", None)
    return Scheme(**data)


def get_scheme(conn: sqlite3.Connection, slug: str) -> Scheme | None:
    row = conn.execute("SELECT * FROM schemes WHERE slug = ?", (slug,)).fetchone()
    return _row_to_scheme(row) if row else None


def get_schemes(conn: sqlite3.Connection, slugs: list[str]) -> dict[str, Scheme]:
    if not slugs:
        return {}
    placeholders = ",".join("?" for _ in slugs)
    rows = conn.execute(f"SELECT * FROM schemes WHERE slug IN ({placeholders})", slugs)
    return {r["slug"]: _row_to_scheme(r) for r in rows}


def iter_schemes_for_indexing(conn: sqlite3.Connection) -> Iterator[Scheme]:
    rows = conn.execute("SELECT * FROM schemes WHERE retired = 0 AND detail_fetched = 1")
    for row in rows:
        yield _row_to_scheme(row)


def slugs_missing_detail(conn: sqlite3.Connection) -> list[str]:
    return [
        r["slug"] for r in conn.execute(
            "SELECT slug FROM schemes WHERE detail_fetched = 0 AND retired = 0"
        )
    ]


def scheme_facets(conn: sqlite3.Connection, slug: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in conn.execute(
        "SELECT identifier, value FROM scheme_facets WHERE slug = ? ORDER BY identifier, value",
        (slug,),
    ):
        out.setdefault(r["identifier"], []).append(r["value"])
    return out


def counts(conn: sqlite3.Connection) -> dict:
    def one(sql: str) -> int:
        return conn.execute(sql).fetchone()[0]

    return {
        "schemes": one("SELECT COUNT(*) FROM schemes WHERE retired = 0"),
        "schemes_with_detail": one(
            "SELECT COUNT(*) FROM schemes WHERE retired = 0 AND detail_fetched = 1"
        ),
        "retired": one("SELECT COUNT(*) FROM schemes WHERE retired = 1"),
        "facet_rows": one("SELECT COUNT(*) FROM scheme_facets"),
        "schemes_with_facets": one("SELECT COUNT(DISTINCT slug) FROM scheme_facets"),
        "age_rows": one("SELECT COUNT(*) FROM scheme_ages"),
    }


def last_sync(conn: sqlite3.Connection) -> SyncReport | None:
    row = conn.execute("SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        return None
    return SyncReport(
        started_at=datetime.fromisoformat(row["started_at"]),
        finished_at=datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None,
        added=row["added"], updated=row["updated"], unchanged=row["unchanged"],
        retired=row["retired"], failed=row["failed"], total_seen=row["total_seen"],
        notes=json.loads(row["notes"] or "[]"),
    )
