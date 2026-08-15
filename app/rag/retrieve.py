"""Hybrid retrieval, gated by structured eligibility.

Plain vector RAG is the wrong tool for "what am I eligible for". Two failure
modes show up immediately:

  * Eligibility is structural, not semantic. "Widow pension, Bihar, age 65"
    embeds almost identically whether the scheme is for Bihar or Kerala, for
    widows or for orphans. Cosine similarity cannot express *must*.
  * Scheme names are near-duplicates at scale. Hundreds of state scholarships
    share vocabulary, so dense search alone returns a plausible-looking wrong
    state constantly.

So retrieval runs in three stages:

  1. **Structured pre-filter** over the recovered facet tables - a hard SQL gate
     that removes schemes the person simply cannot apply for. Deliberately
     recall-oriented (see app/facets.py): coarse or missing data keeps a scheme
     in the pool rather than dropping it.
  2. **Hybrid search** inside what survives: dense vectors for "means the same
     thing", BM25 for "says the same words". BM25 catches the exact scheme name
     or acronym a user typed; vectors catch the paraphrase.
  3. **Reciprocal Rank Fusion** to merge the two rankings without having to
     calibrate a cosine distance against a BM25 score - they are not on
     comparable scales, and RRF needs only the ranks.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field

from app import db
from app.config import RETRIEVE_CANDIDATE_POOL, RETRIEVE_TOP_K
from app.facets import build_prefilter
from app.models import Scheme, UserProfile
from app.rag import embed
from app.rag.store import get_store

log = logging.getLogger(__name__)

RRF_K = 60

_STOPWORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "can", "do", "does", "for",
    "from", "get", "give", "has", "have", "how", "i", "if", "in", "is", "it", "me",
    "my", "of", "on", "or", "que", "she", "that", "the", "there", "they", "this",
    "to", "want", "was", "we", "what", "which", "who", "will", "with", "you", "your",
    "scheme", "schemes", "government", "govt", "yojana", "apply", "eligible",
    "eligibility", "please", "tell", "know", "need", "am",
}


@dataclass
class RetrievedScheme:
    slug: str
    name: str
    score: float
    scheme: Scheme
    sections: dict[str, str] = field(default_factory=dict)
    dense_rank: int | None = None
    lexical_rank: int | None = None

    @property
    def source_url(self) -> str:
        return self.scheme.source_url


@dataclass
class RetrievalResult:
    schemes: list[RetrievedScheme]
    candidate_count: int
    total_schemes: int
    prefilter_reasons: list[str]
    dense_hits: int = 0
    lexical_hits: int = 0
    latency_ms: int = 0
    query_used: str = ""

    def as_diagnostics(self) -> dict:
        return {
            "candidates_after_prefilter": self.candidate_count,
            "total_schemes": self.total_schemes,
            "prefilter": self.prefilter_reasons,
            "dense_hits": self.dense_hits,
            "lexical_hits": self.lexical_hits,
            "returned": len(self.schemes),
            "latency_ms": self.latency_ms,
            "query_used": self.query_used,
        }


# --------------------------------------------------------------------------
# Stage 1 - structured pre-filter
# --------------------------------------------------------------------------

def prefilter_slugs(conn: sqlite3.Connection, profile: UserProfile) -> tuple[list[str], list[str]]:
    where, params, reasons = build_prefilter(profile)
    sql = (
        "SELECT s.slug FROM schemes s "
        "WHERE s.retired = 0 AND s.detail_fetched = 1 AND " + where
    )
    rows = conn.execute(sql, params).fetchall()
    return [r["slug"] for r in rows], reasons


# --------------------------------------------------------------------------
# Stage 2a - lexical (BM25 via FTS5)
# --------------------------------------------------------------------------

def _fts_query(text: str) -> str | None:
    """Build a safe FTS5 MATCH expression.

    User text goes nowhere near the FTS parser directly: an apostrophe or a bare
    `OR` would be a syntax error, and `*` or `NEAR` would be an injection into
    the query language. We keep word characters only and OR the terms together.
    """
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    terms = [t for t in tokens if len(t) > 2 and t not in _STOPWORDS]
    if not terms:
        terms = [t for t in tokens if len(t) > 2]
    if not terms:
        return None
    # Quote each term so FTS5 treats it as a literal, never as an operator.
    unique = list(dict.fromkeys(terms))[:24]
    return " OR ".join(f'"{t}"' for t in unique)


def lexical_search(conn: sqlite3.Connection, query: str, limit: int) -> list[str]:
    match = _fts_query(query)
    if not match:
        return []
    try:
        rows = conn.execute(
            """
            SELECT slug, bm25(schemes_fts, 0.0, 10.0, 8.0, 3.0, 4.0, 2.0, 1.0) AS score
            FROM schemes_fts
            WHERE schemes_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        log.warning("FTS query failed for %r: %s", match, exc)
        return []
    return [r["slug"] for r in rows]


# --------------------------------------------------------------------------
# Stage 2b - dense
# --------------------------------------------------------------------------

def dense_search(
    query: str,
    limit: int,
    candidates: set[str] | None,
    conn: sqlite3.Connection | None = None,
) -> list[tuple[str, str, str]]:
    """Returns (slug, section, text) ordered best first.

    The candidate set is applied inside the store as a row selection, so the
    structured pre-filter genuinely shrinks the work rather than being a filter
    applied after the fact to results that were already ranked against schemes
    the person cannot apply for.
    """
    store = get_store()
    if store.count() == 0:
        return []

    vector = embed.embed_query(query)
    # Over-fetch: several chunks of one scheme routinely occupy adjacent ranks,
    # and we want `limit` distinct schemes out the other side.
    hits = store.query(vector, n=limit * 4, candidates=candidates, conn=conn)
    return [(hit.slug, hit.section, hit.text) for hit in hits]


# --------------------------------------------------------------------------
# Stage 3 - fusion
# --------------------------------------------------------------------------

def _rrf(rankings: list[list[str]], weights: list[float] | None = None) -> dict[str, float]:
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=False):
        for rank, slug in enumerate(ranking):
            scores[slug] = scores.get(slug, 0.0) + weight / (RRF_K + rank + 1)
    return scores


def retrieve(
    query: str,
    profile: UserProfile | None = None,
    top_k: int = RETRIEVE_TOP_K,
    conn: sqlite3.Connection | None = None,
    *,
    use_prefilter: bool = True,
    use_dense: bool = True,
    use_lexical: bool = True,
) -> RetrievalResult:
    """The three `use_*` flags exist so the eval harness can ablate each stage
    and show what it actually contributes, rather than asserting it helps."""
    started = time.perf_counter()
    profile = profile or UserProfile()
    owns_conn = conn is None
    conn = conn or db.connect()

    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM schemes WHERE retired = 0 AND detail_fetched = 1"
        ).fetchone()[0]

        candidates: set[str] | None = None
        reasons: list[str] = []
        candidate_count = total

        if use_prefilter:
            candidate_list, reasons = prefilter_slugs(conn, profile)
            candidates = set(candidate_list)

            # A pre-filter that eliminates everything is a bug in the profile,
            # not a true answer. Fall back to the whole catalogue and say so,
            # rather than confidently telling someone no scheme exists for them.
            if not candidates:
                reasons.append("pre-filter matched nothing; searching all schemes instead")
                candidates = None
            else:
                candidate_count = len(candidates)
        else:
            reasons.append("pre-filter disabled (ablation)")

        dense_slugs: list[str] = []
        sections: dict[str, dict[str, str]] = {}
        if use_dense:
            dense = dense_search(query, max(top_k * 3, RETRIEVE_CANDIDATE_POOL), candidates, conn)
            for slug, section, text in dense:
                if slug not in sections:
                    sections[slug] = {}
                    dense_slugs.append(slug)
                sections[slug].setdefault(section, text)

        lexical_slugs: list[str] = []
        if use_lexical:
            lexical_all = lexical_search(conn, query, max(top_k * 6, 60))
            lexical_slugs = [s for s in lexical_all if candidates is None or s in candidates]

        # Dense is weighted higher: it is the better generaliser over Hinglish
        # and paraphrase, while BM25 is here to rescue exact names and acronyms.
        fused = _rrf([dense_slugs, lexical_slugs], weights=[1.0, 0.7])
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        schemes = db.get_schemes(conn, [slug for slug, _ in ordered])
        results: list[RetrievedScheme] = []
        for slug, score in ordered:
            scheme = schemes.get(slug)
            if scheme is None:
                continue
            results.append(
                RetrievedScheme(
                    slug=slug,
                    name=scheme.name,
                    score=round(score, 6),
                    scheme=scheme,
                    sections=sections.get(slug, {}),
                    dense_rank=dense_slugs.index(slug) if slug in dense_slugs else None,
                    lexical_rank=lexical_slugs.index(slug) if slug in lexical_slugs else None,
                )
            )

        return RetrievalResult(
            schemes=results,
            candidate_count=candidate_count,
            total_schemes=total,
            prefilter_reasons=reasons,
            dense_hits=len(dense_slugs),
            lexical_hits=len(lexical_slugs),
            latency_ms=int((time.perf_counter() - started) * 1000),
            query_used=query,
        )
    finally:
        if owns_conn:
            conn.close()
