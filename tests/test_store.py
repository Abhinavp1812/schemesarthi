"""The vector store replaced Chroma, so it needs to earn that with tests.

Exactness is the point: unlike an ANN index these results are deterministic, so
the tests can assert an exact ordering rather than "roughly the right thing".
"""

from __future__ import annotations

import numpy as np
import pytest

from app import config, db
from app.rag.store import DTYPE, VectorStore


def unit(*values: float) -> bytes:
    vector = np.asarray(values, dtype=DTYPE)
    return (vector / np.linalg.norm(vector)).tobytes()


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "vec.db")
    db.init_db()
    with db.session() as conn:
        conn.executemany(
            "INSERT INTO chunks (id, slug, section, text, content_hash, dim, vector)"
            " VALUES (?,?,?,?,?,?,?)",
            [
                ("a::eligibility::0", "a", "eligibility", "widow pension bihar", "h1", 3,
                 unit(1, 0, 0)),
                ("a::benefits::0", "a", "benefits", "rs 400 per month", "h1", 3,
                 unit(0.9, 0.1, 0)),
                ("b::eligibility::0", "b", "eligibility", "girl scholarship kerala", "h2", 3,
                 unit(0, 1, 0)),
                ("c::eligibility::0", "c", "eligibility", "farmer loan", "h3", 3,
                 unit(0, 0, 1)),
            ],
        )
    return VectorStore()


class TestVectorStore:
    def test_counts_chunks(self, store):
        assert store.count() == 4

    def test_nearest_is_exact_not_approximate(self, store):
        hits = store.query([1, 0, 0], n=1)
        assert [h.chunk_id for h in hits] == ["a::eligibility::0"]
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    def test_results_are_ordered_by_similarity(self, store):
        hits = store.query([1, 0, 0], n=4)
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_query_vector_is_normalised(self, store):
        # An unnormalised query must not inflate scores past 1.
        hits = store.query([50, 0, 0], n=1)
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    def test_candidate_filter_restricts_results(self, store):
        hits = store.query([1, 0, 0], n=4, candidates={"b", "c"})
        assert {h.slug for h in hits} == {"b", "c"}

    def test_empty_candidate_set_returns_nothing(self, store):
        # The pre-filter matching nothing must not silently fall back to a
        # global search - `retrieve()` handles that case explicitly.
        assert store.query([1, 0, 0], n=4, candidates=set()) == []

    def test_unknown_candidate_slug_is_ignored(self, store):
        assert store.query([1, 0, 0], n=4, candidates={"a", "nope"}) != []

    def test_n_larger_than_corpus_is_safe(self, store):
        assert len(store.query([1, 0, 0], n=999)) == 4

    def test_hits_carry_their_text(self, store):
        hits = store.query([0, 0, 1], n=1)
        assert hits[0].text == "farmer loan"
        assert hits[0].section == "eligibility"

    def test_empty_index_returns_no_hits(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "DB_PATH", tmp_path / "empty.db")
        db.init_db()
        empty = VectorStore()
        assert empty.count() == 0
        assert empty.query([1, 0, 0], n=5) == []

    def test_invalidate_picks_up_new_rows(self, store):
        assert store.count() == 4
        with db.session() as conn:
            conn.execute(
                "INSERT INTO chunks (id, slug, section, text, content_hash, dim, vector)"
                " VALUES (?,?,?,?,?,?,?)",
                ("d::overview::0", "d", "overview", "new scheme", "h4", 3, unit(1, 1, 0)),
            )
        assert store.count() == 4, "cache should not see the write until invalidated"
        store.invalidate()
        assert store.count() == 5
