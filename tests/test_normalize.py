"""The normalizer is where upstream mess is contained, so it gets real tests."""

from __future__ import annotations

from app.ingest.normalize import clean_markdown, scheme_from_detail, summary_from_hit


class TestCleanMarkdown:
    def test_double_escaped_entities_are_unescaped(self):
        # The CMS stores escaped HTML and the API escapes it again on the way out.
        cleaned = clean_markdown("The scheme &amp;quot;Kiran&amp;quot; helps")
        assert cleaned == 'The scheme "Kiran" helps'

    def test_br_tags_become_newlines_not_literal_text(self):
        assert "<br>" not in (clean_markdown("line one<br>line two") or "")
        assert clean_markdown("line one<br>line two") == "line one\nline two"

    def test_list_structure_survives(self):
        cleaned = clean_markdown("\n- First criterion.\n- Second criterion.\n<br>\n\n")
        assert cleaned == "- First criterion.\n- Second criterion."

    def test_empty_and_whitespace_only_become_none(self):
        assert clean_markdown("") is None
        assert clean_markdown(None) is None
        assert clean_markdown("<br>\n\n  ") is None

    def test_non_breaking_spaces_are_normalised(self):
        assert clean_markdown("a b") == "a b"


class TestSummaryFromHit:
    def test_extracts_core_fields(self):
        summary = summary_from_hit({
            "fields": {
                "slug": "pmsby", "schemeName": "Pradhan Mantri Suraksha Bima Yojana",
                "schemeShortTitle": "PMSBY", "level": "Central",
                "beneficiaryState": ["All"], "nodalMinistryName": "Ministry Of Finance",
                "schemeCategory": ["Banking"], "tags": ["Insurance"],
                "briefDescription": "An accident insurance scheme.",
            }
        })
        assert summary is not None
        assert summary.slug == "pmsby"
        assert summary.ministry == "Ministry Of Finance"

    def test_all_is_not_treated_as_a_state(self):
        # "All" means nationwide; storing it as a state would make every central
        # scheme look like it belongs to a state called "All".
        summary = summary_from_hit({
            "fields": {"slug": "x", "schemeName": "X", "beneficiaryState": ["All"]}
        })
        assert summary.state is None

    def test_real_state_is_kept(self):
        summary = summary_from_hit({
            "fields": {"slug": "x", "schemeName": "X", "beneficiaryState": ["Bihar"]}
        })
        assert summary.state == "Bihar"

    def test_row_without_slug_is_rejected(self):
        assert summary_from_hit({"fields": {"schemeName": "No slug"}}) is None


class TestSchemeFromDetail:
    def test_null_payload_returns_none(self):
        # The portal answers 200 with data:null for some listed schemes. That is
        # an upstream gap the crawler must survive, not an exception.
        assert scheme_from_detail(None) is None
        assert scheme_from_detail({}) is None

    def test_label_value_pairs_are_flattened(self):
        scheme = scheme_from_detail({
            "slug": "pks",
            "en": {
                "basicDetails": {
                    "schemeName": "Pratibha Kiran",
                    "level": {"value": "state", "label": "State"},
                    "state": {"value": 23, "label": "Madhya Pradesh"},
                    "nodalMinistryName": {"value": 1, "label": "Higher Education"},
                    "schemeCategory": [{"value": "a", "label": "Education & Learning"}],
                    "targetBeneficiaries": [{"value": "individual", "label": "Individual"}],
                    "tags": ["SCHOLARSHIP"],
                },
                "schemeContent": {
                    "benefits_md": "\n- Assistance up to Rs 5000.\n<br>\n",
                    "briefDescription": "A scholarship.",
                    "benefitTypes": {"id": 1, "value": "cash", "label": "Cash"},
                },
                "eligibilityCriteria": {
                    "eligibilityDescription_md": "\n1. Must be a resident of MP.\n"
                },
            },
        })
        assert scheme is not None
        assert scheme.level == "State"
        assert scheme.state == "Madhya Pradesh"
        assert scheme.categories == ["Education & Learning"]
        assert scheme.benefit_type == "Cash"
        assert scheme.benefits == "- Assistance up to Rs 5000."
        assert scheme.eligibility_text == "1. Must be a resident of MP."
        assert scheme.source_url == "https://www.myscheme.gov.in/schemes/pks"

    def test_documents_required_is_null_not_invented(self):
        # The public API exposes no documents field. Leaving it null keeps the
        # answer honest; inventing one would cite a document list we never saw.
        scheme = scheme_from_detail({
            "slug": "x", "en": {"basicDetails": {"schemeName": "X"}, "schemeContent": {}}
        })
        assert scheme.documents_required is None

    def test_application_process_keeps_mode_and_url(self):
        scheme = scheme_from_detail({
            "slug": "x",
            "en": {
                "basicDetails": {"schemeName": "X"},
                "schemeContent": {},
                "applicationProcess": [
                    {"mode": "Online", "url": "https://portal.example",
                     "process_md": "Step 1: register."}
                ],
            },
        })
        assert "Online" in scheme.application_process
        assert "https://portal.example" in scheme.application_process
        assert "Step 1: register." in scheme.application_process
