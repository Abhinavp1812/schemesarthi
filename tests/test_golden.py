"""Integrity checks on the hand-verified golden set.

These do not call an LLM. They assert that every case still points at a real
scheme and that its justifying quote is still literally present in the crawled
eligibility text - so if the government rewrites a criterion, the golden set
fails loudly instead of quietly grading against text that no longer exists.

Skipped when the catalogue has not been crawled, so a fresh clone still has a
green suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import config, db

GOLDEN = Path(__file__).parent.parent / "eval" / "golden_cases.json"


def load_cases() -> list[dict]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


@pytest.fixture(scope="module")
def crawled():
    if not config.DB_PATH.exists():
        pytest.skip("no crawled database; run python -m app.ingest.crawl --full")
    conn = db.connect()
    count = conn.execute(
        "SELECT COUNT(*) FROM schemes WHERE detail_fetched = 1"
    ).fetchone()[0]
    if count == 0:
        conn.close()
        pytest.skip("database has no scheme detail text yet")
    yield conn
    conn.close()


class TestGoldenSetIntegrity:
    def test_file_parses_and_is_not_empty(self):
        assert len(load_cases()) >= 10

    def test_case_ids_are_unique(self):
        ids = [c["id"] for c in load_cases()]
        assert len(set(ids)) == len(ids)

    def test_expected_values_are_valid(self):
        valid = {"eligible", "not_eligible", "needs_more_info"}
        assert all(c["expected"] in valid for c in load_cases())

    def test_set_covers_all_three_verdicts(self):
        # A set of only negatives is passed by a model that always says no, and
        # a set with no `needs_more_info` never tests the distinction the whole
        # three-way verdict exists for.
        expected = {c["expected"] for c in load_cases()}
        assert expected == {"eligible", "not_eligible", "needs_more_info"}

    def test_same_scheme_appears_with_different_verdicts(self):
        # At least one scheme must appear under more than one expected verdict.
        # Otherwise a model could score well by memorising schemes rather than
        # reasoning about the profile in front of it.
        by_slug: dict[str, set[str]] = {}
        for case in load_cases():
            by_slug.setdefault(case["slug"], set()).add(case["expected"])
        assert any(len(verdicts) > 1 for verdicts in by_slug.values())

    @pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["id"])
    def test_scheme_still_exists(self, case, crawled):
        row = crawled.execute(
            "SELECT eligibility_text FROM schemes WHERE slug = ?", (case["slug"],)
        ).fetchone()
        assert row is not None, f"{case['slug']} is no longer in the catalogue"
        assert row["eligibility_text"], f"{case['slug']} has no eligibility text"

    @pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["id"])
    def test_quote_is_still_present_verbatim(self, case, crawled):
        row = crawled.execute(
            "SELECT eligibility_text FROM schemes WHERE slug = ?", (case["slug"],)
        ).fetchone()
        if row is None or not row["eligibility_text"]:
            pytest.skip(f"{case['slug']} unavailable")
        assert case["quote"] in row["eligibility_text"], (
            f"the criterion justifying {case['id']} is no longer in the published text; "
            f"re-verify the case rather than editing the quote to match"
        )

    @pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["id"])
    def test_profile_is_valid(self, case):
        from app.models import UserProfile

        UserProfile(**case["profile"])  # raises if a field or enum is wrong
