"""The probes construct their own cases, so the construction needs testing.

A probe that quietly builds ambiguous cases produces a confident number about
nothing. These assert the two properties the probes' conclusions rest on: every
case is genuinely over-age, and every case is answerable from the text.
"""

from __future__ import annotations

import pytest

from app import config, db
from eval.probes import _load_over_age_cases
from tests.conftest import make_scheme


@pytest.fixture()
def seeded_ages(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "probe.db")
    db.init_db()
    with db.session() as conn:
        # Text states 70; recovered window is widened to 75 by the grid.
        db.upsert_detail(conn, make_scheme(
            "capped",
            name="Capped Scheme",
            eligibility_text="Individual bank account holders aged between 18 years "
                             "and 70 years may join this scheme.",
        ))
        conn.execute("UPDATE schemes SET age_min=16, age_max=75, "
                     "age_min_observed=18, age_max_observed=70 WHERE slug='capped'")
        # No age bound recovered at all - must never become a case.
        db.upsert_detail(conn, make_scheme("unbounded", name="Unbounded Scheme"))
        conn.execute("UPDATE schemes SET age_min=NULL, age_max=NULL, "
                     "age_min_observed=NULL, age_max_observed=NULL WHERE slug='unbounded'")
        # Age-bounded, but the prose never states a number - unfair to score.
        db.upsert_detail(conn, make_scheme(
            "silent", name="Silent Scheme",
            eligibility_text="The applicant must be a permanent resident of the state "
                             "and must not already receive a similar benefit.",
        ))
        conn.execute("UPDATE schemes SET age_min=16, age_max=75, "
                     "age_min_observed=18, age_max_observed=70 WHERE slug='silent'")
    return tmp_path


class TestOverAgeCaseConstruction:
    def test_builds_a_case_for_a_scheme_with_a_stated_cap(self, seeded_ages):
        slugs = {c["slug"] for c, _age in _load_over_age_cases(10)}
        assert "capped" in slugs

    def test_test_age_is_above_the_widened_bound(self, seeded_ages):
        # The widened bound is 75, so the true cut-off is at most 75. Testing at
        # 76 is over-age no matter where the real limit sits.
        cases = {c["slug"]: age for c, age in _load_over_age_cases(10)}
        assert cases["capped"] == 76

    def test_skips_schemes_with_no_recovered_age_bound(self, seeded_ages):
        assert "unbounded" not in {c["slug"] for c, _a in _load_over_age_cases(10)}

    def test_skips_schemes_whose_text_never_states_an_age(self, seeded_ages):
        # Scoring these would measure the data's silence, not the model.
        assert "silent" not in {c["slug"] for c, _a in _load_over_age_cases(10)}

    def test_cards_carry_what_the_prompt_needs(self, seeded_ages):
        card, _age = _load_over_age_cases(1)[0]
        for field in ("slug", "name", "eligibility_text", "state", "level"):
            assert field in card

    def test_sampling_is_deterministic(self, seeded_ages):
        assert _load_over_age_cases(5) == _load_over_age_cases(5)

    def test_respects_the_limit(self, seeded_ages):
        assert len(_load_over_age_cases(1)) <= 1

    def test_empty_database_yields_no_cases(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "DB_PATH", tmp_path / "empty.db")
        db.init_db()
        assert _load_over_age_cases(10) == []
