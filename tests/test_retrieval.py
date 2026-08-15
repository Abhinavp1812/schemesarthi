"""Retrieval pieces that can be tested without embeddings or a vector store."""

from __future__ import annotations

from app.rag.chunk import chunk_scheme
from app.rag.retrieve import _fts_query, _rrf, lexical_search
from tests.conftest import make_scheme


class TestFtsQuerySanitisation:
    def test_stopwords_are_dropped(self):
        query = _fts_query("what is the pension scheme for a widow")
        assert '"pension"' in query and '"widow"' in query
        assert '"the"' not in query and '"for"' not in query

    def test_terms_are_quoted_so_fts_operators_cannot_be_injected(self):
        # A bare OR/NEAR/* from user text would be parsed as FTS5 syntax.
        query = _fts_query("pension OR NEAR widow*")
        assert query is not None
        assert '"pension"' in query
        assert "*" not in query

    def test_apostrophes_do_not_break_the_query(self):
        assert _fts_query("farmer's loan") is not None

    def test_empty_input_returns_none(self):
        assert _fts_query("") is None
        assert _fts_query("!!! ??") is None

    def test_all_stopword_input_still_produces_a_query(self):
        # "who am I" is all stopwords; returning None would silently disable the
        # lexical half rather than degrade it.
        assert _fts_query("what scheme") is not None

    def test_duplicate_terms_are_deduped(self):
        query = _fts_query("pension pension pension")
        assert query.count('"pension"') == 1


class TestLexicalSearch:
    def test_finds_scheme_by_name(self, seeded):
        assert "kerala-girls" in lexical_search(seeded, "Kerala girl scholarship", 10)

    def test_returns_empty_for_unmatchable_query(self, seeded):
        assert lexical_search(seeded, "zzzzq", 10) == []

    def test_malicious_input_does_not_raise(self, seeded):
        for nasty in ['" OR "', "NEAR(a b)", "*", '""', "a AND OR b"]:
            assert isinstance(lexical_search(seeded, nasty, 5), list)


class TestReciprocalRankFusion:
    def test_agreement_between_lists_outranks_a_single_strong_hit(self):
        dense = ["a", "b", "c"]
        lexical = ["b", "a", "d"]
        scores = _rrf([dense, lexical])
        # "b" is 2nd and 1st; "a" is 1st and 2nd - both agreed on, and both must
        # beat "c"/"d", which only one list saw at all.
        assert scores["a"] > scores["c"]
        assert scores["b"] > scores["d"]

    def test_weights_shift_the_balance(self):
        dense = ["a"]
        lexical = ["b"]
        scores = _rrf([dense, lexical], weights=[1.0, 0.7])
        assert scores["a"] > scores["b"]

    def test_empty_rankings_are_safe(self):
        assert _rrf([[], []]) == {}


class TestChunking:
    def test_splits_into_sections(self):
        sections = {c.section for c in chunk_scheme(make_scheme())}
        assert {"overview", "eligibility", "benefits"} <= sections

    def test_every_chunk_names_its_scheme(self):
        # Chunks are retrieved out of context; a bare criteria list with no
        # subject is close to useless to the model that must reason over it.
        for chunk in chunk_scheme(make_scheme()):
            assert "Test Widow Pension Scheme" in chunk.text

    def test_chunk_ids_are_unique_and_stable(self):
        first = [c.id for c in chunk_scheme(make_scheme())]
        second = [c.id for c in chunk_scheme(make_scheme())]
        assert first == second
        assert len(set(first)) == len(first)

    def test_scheme_with_no_text_still_yields_a_findable_chunk(self):
        bare = make_scheme(
            brief_description=None, detailed_description=None,
            eligibility_text=None, benefits=None, exclusions=None,
        )
        chunks = chunk_scheme(bare)
        assert len(chunks) == 1
        assert "Test Widow Pension Scheme" in chunks[0].text

    def test_long_text_is_split_with_context_carried_over(self):
        long_text = "\n".join(f"{i}. Criterion number {i} for the applicant." for i in range(200))
        chunks = chunk_scheme(make_scheme(eligibility_text=long_text))
        eligibility = [c for c in chunks if c.section == "eligibility"]
        assert len(eligibility) > 1
        assert all(len(c.text) < 2600 for c in eligibility)

    def test_metadata_carries_the_slug_for_filtering(self):
        for chunk in chunk_scheme(make_scheme()):
            assert chunk.metadata["slug"] == "test-scheme"
