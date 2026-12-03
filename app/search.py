"""Phase 4b - find the right schemes for a person. Three stages:

  1. PRE-FILTER (SQL over facets)  removes schemes the person cannot apply for
                                   at all: wrong state, wrong gender, ...
  2. TWO SEARCHES on what's left:
       keyword (BM25)   exact words and scheme names/acronyms
       meaning (vectors) paraphrases
  3. RECIPROCAL RANK FUSION        merge the two ranked lists into one

Why RRF? BM25 scores look like -7.3, cosine scores like 0.61. They are on
different scales, so adding them is meaningless. RRF ignores the scores and
uses only the RANK:   score = sum over lists of 1 / (60 + rank)
A scheme ranked high in BOTH lists wins; one ranked high in only one list
still gets a fair chance.

Why no vector database? ~14k vectors x 512 numbers = 28 MB. Comparing a
question against ALL of them is one matrix multiply: a few milliseconds, and
exact (a vector DB gives approximate answers to save time we don't need to save).
"""

import re
from functools import lru_cache

import numpy as np

from app import db, llm
from app.facets import Profile, prefilter_sql

RRF_K = 60          # standard constant from the RRF paper; dampens the top ranks
POOL = 60           # how deep we read each ranked list before fusing

_STOP = set("a an the of for to in on and or is are be with by from at as i me my "
            "we our you your it this that what which who how can any scheme schemes "
            "yojana".split())

_matrix = None      # all chunk vectors, loaded once:  (n_chunks, 512)
_chunk_slugs = None  # slug for each row of _matrix


def _load_vectors():
    global _matrix, _chunk_slugs
    if _matrix is None:
        with db.session() as conn:
            rows = conn.execute("SELECT slug, vector FROM chunks WHERE vector IS NOT NULL").fetchall()
        if not rows:
            raise RuntimeError("No vectors yet. Run:  python -m app.index")
        _matrix = np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
        _chunk_slugs = np.array([r["slug"] for r in rows])
    return _matrix, _chunk_slugs


def allowed_slugs(profile: Profile) -> tuple[set[str], list[str]]:
    """Stage 1. Returns the surviving slugs and human-readable reasons."""
    where, params, why = prefilter_sql(profile)
    with db.session() as conn:
        rows = conn.execute(f"SELECT s.slug FROM schemes s WHERE s.retired = 0 AND {where}",
                            params).fetchall()
    return {r["slug"] for r in rows}, why


def keyword_ranking(query: str, allowed: set[str]) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in _STOP and len(w) > 1]
    if not words:
        return []
    fts_query = " OR ".join(f'"{w}"' for w in words)   # any word may match; BM25 ranks
    with db.session() as conn:
        rows = conn.execute(
            "SELECT slug FROM schemes_fts WHERE schemes_fts MATCH ? "
            "ORDER BY bm25(schemes_fts, 0, 5.0, 1.0) LIMIT 1000",   # name matches weigh 5x
            (fts_query,),
        ).fetchall()
    return [r["slug"] for r in rows if r["slug"] in allowed][:POOL]


def find_by_name(name: str, state: str | None = None) -> dict | None:
    """'Tell me about PM Kisan' -> that ONE scheme, or None.

    Strict on purpose: EVERY word they typed must be in the scheme's name.
    "Sukanya Samriddhi" isn't on myScheme at all, and a loose match returned
    "Kisan Samriddhi Yojana" - confidently explaining the wrong scheme is worse
    than saying we don't have it. Among matches, central schemes and the user's
    own state come first ("Ayushman Bharat" = the central PM-JAY)."""
    words = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in _STOP]
    if not words:
        return None
    match = " AND ".join(f'name : "{w}"' for w in words)
    with db.session() as conn:
        rows = conn.execute(
            "SELECT s.slug, s.name, s.state, s.level, s.brief_description, s.eligibility_text, "
            "s.benefits, s.age_min, s.age_max FROM schemes_fts f JOIN schemes s ON s.slug = f.slug "
            "WHERE schemes_fts MATCH ? AND s.retired = 0 "
            "ORDER BY (s.state IS NULL OR s.state = ?) DESC, bm25(schemes_fts, 0, 5.0, 1.0) LIMIT 1",
            (match, state or ""),
        ).fetchall()
    return dict(rows[0]) if rows else None


@lru_cache(maxsize=512)
def _query_vector(query: str) -> np.ndarray:
    """Same question twice (eval runs, a user re-asking) = one embedding call."""
    q = np.asarray(llm.embed([query])[0], dtype=np.float32)
    return q / np.linalg.norm(q)


def meaning_ranking(query: str, allowed: set[str]) -> list[str]:
    matrix, slugs = _load_vectors()
    q = _query_vector(query)
    scores = matrix @ q                                  # cosine similarity with every chunk
    scores[~np.isin(slugs, list(allowed))] = -np.inf     # filtered-out schemes can't win
    ranked, seen = [], set()
    for i in np.argsort(-scores):                        # best chunk first
        if scores[i] == -np.inf or len(ranked) >= POOL:
            break
        if slugs[i] not in seen:                         # a scheme counts once (its best chunk)
            seen.add(slugs[i])
            ranked.append(str(slugs[i]))
    return ranked


def rrf(*rankings: list[str]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, slug in enumerate(ranking, start=1):
            scores[slug] = scores.get(slug, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def search(query: str, profile: Profile | None = None, top_k: int = 8,
           mode: str = "hybrid", use_filter: bool = True) -> dict:
    """mode = hybrid | keyword | meaning. use_filter=False skips stage 1.
    Those switches exist so Phase 7 can measure what each part contributes."""
    profile = profile or Profile()
    if use_filter:
        allowed, why = allowed_slugs(profile)
    else:
        with db.session() as conn:
            allowed = {r["slug"] for r in conn.execute("SELECT slug FROM schemes WHERE retired = 0")}
        why = ["pre-filter disabled"]

    lists = []
    if mode in ("hybrid", "keyword"):
        lists.append(keyword_ranking(query, allowed))
    if mode in ("hybrid", "meaning"):
        lists.append(meaning_ranking(query, allowed))
    fused = rrf(*lists)[:top_k]

    with db.session() as conn:
        rows = {r["slug"]: dict(r) for r in conn.execute(
            f"SELECT slug, name, state, level, brief_description, eligibility_text, benefits, "
            f"age_min, age_max "
            f"FROM schemes WHERE slug IN ({','.join('?' * len(fused))})", [s for s, _ in fused])}
    return {
        "pool_size": len(allowed),
        "filter_reasons": why,
        "results": [{**rows[s], "score": round(sc, 4)} for s, sc in fused if s in rows],
    }
