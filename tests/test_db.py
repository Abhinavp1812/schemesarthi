"""Change detection is what makes the weekly sync cheap, so it gets tested
directly rather than trusted."""

from __future__ import annotations

from app import db
from tests.conftest import make_scheme


class TestContentHash:
    def test_identical_content_hashes_identically(self):
        assert db.compute_content_hash(make_scheme()) == db.compute_content_hash(make_scheme())

    def test_changed_eligibility_changes_the_hash(self):
        before = db.compute_content_hash(make_scheme())
        after = db.compute_content_hash(make_scheme(eligibility_text="Now open to everyone."))
        assert before != after

    def test_tag_reordering_does_not_change_the_hash(self):
        # The API does not guarantee list ordering. Without sorting, a re-crawl
        # that returned the same tags in a different order would re-embed the
        # entire catalogue every week for nothing.
        a = db.compute_content_hash(make_scheme(tags=["pension", "widow"]))
        b = db.compute_content_hash(make_scheme(tags=["widow", "pension"]))
        assert a == b


class TestUpsert:
    def test_first_write_is_added(self, conn):
        assert db.upsert_detail(conn, make_scheme()) == "added"

    def test_identical_rewrite_is_unchanged(self, conn):
        db.upsert_detail(conn, make_scheme())
        assert db.upsert_detail(conn, make_scheme()) == "unchanged"

    def test_modified_rewrite_is_updated(self, conn):
        db.upsert_detail(conn, make_scheme())
        assert db.upsert_detail(conn, make_scheme(benefits="- Rs 900 per month")) == "updated"

    def test_round_trip_preserves_fields(self, conn):
        db.upsert_detail(conn, make_scheme())
        loaded = db.get_scheme(conn, "test-scheme")
        assert loaded.name == "Test Widow Pension Scheme"
        assert loaded.categories == ["Social welfare & Empowerment"]
        assert loaded.dbt_scheme is True
        assert loaded.source_url == "https://www.myscheme.gov.in/schemes/test-scheme"

    def test_summary_write_does_not_clobber_detail_text(self, conn):
        from app.models import SchemeSummary

        db.upsert_detail(conn, make_scheme())
        db.upsert_summaries(
            conn, [SchemeSummary(slug="test-scheme", name="Test Widow Pension Scheme")]
        )
        # A catalogue pass runs before the detail pass on every sync; if it
        # nulled the long-form text, the index would be rebuilt from empty rows.
        assert db.get_scheme(conn, "test-scheme").eligibility_text is not None


class TestRetirement:
    def test_missing_scheme_is_retired_not_deleted(self, conn):
        db.upsert_detail(conn, make_scheme("a"))
        db.upsert_detail(conn, make_scheme("b"))
        retired = db.mark_retired(conn, {"a"})
        assert retired == 1
        assert db.get_scheme(conn, "b") is not None          # history is kept
        assert db.counts(conn)["schemes"] == 1               # but it is not live

    def test_returning_scheme_is_revived(self, conn):
        db.upsert_detail(conn, make_scheme("a"))
        db.mark_retired(conn, set())
        db.upsert_detail(conn, make_scheme("a"))
        assert db.counts(conn)["retired"] == 0


class TestFullTextIndex:
    def test_scheme_is_searchable_after_write(self, conn):
        db.upsert_detail(conn, make_scheme())
        rows = conn.execute("SELECT slug FROM schemes_fts WHERE schemes_fts MATCH ?", ('"widow"',))
        assert [r["slug"] for r in rows] == ["test-scheme"]

    def test_rewrite_does_not_duplicate_fts_rows(self, conn):
        db.upsert_detail(conn, make_scheme())
        db.upsert_detail(conn, make_scheme(benefits="- Rs 900"))
        count = conn.execute(
            "SELECT COUNT(*) FROM schemes_fts WHERE slug = 'test-scheme'"
        ).fetchone()[0]
        assert count == 1


class TestFacetStorage:
    def test_facets_round_trip(self, seeded):
        facets = db.scheme_facets(seeded, "bihar-widow")
        assert facets["beneficiaryState"] == ["Bihar"]
        assert facets["gender"] == ["Female"]

    def test_replace_facets_is_idempotent(self, seeded):
        before = db.counts(seeded)["facet_rows"]
        db.replace_facets(seeded, [("bihar-widow", "gender", "Female")])
        assert db.counts(seeded)["facet_rows"] == 1
        assert before > 1
