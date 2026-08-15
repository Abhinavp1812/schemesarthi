"""Shared fixtures. Nothing here touches the network, an LLM, or the real data
directory - the whole suite runs offline against a temporary SQLite file."""

from __future__ import annotations

import sqlite3

import pytest

from app import db
from app.models import Scheme


@pytest.fixture()
def conn(tmp_path) -> sqlite3.Connection:
    path = tmp_path / "test.db"
    db.init_db(path)
    connection = db.connect(path)
    yield connection
    connection.close()


def make_scheme(slug: str = "test-scheme", **overrides) -> Scheme:
    data = {
        "slug": slug,
        "name": "Test Widow Pension Scheme",
        "short_title": "TWPS",
        "level": "State",
        "state": "Bihar",
        "ministry": "Social Welfare Department",
        "categories": ["Social welfare & Empowerment"],
        "tags": ["pension", "widow"],
        "brief_description": "A monthly pension for widows in Bihar.",
        "detailed_description": "The scheme provides a monthly pension to widowed women.",
        "benefits": "- Rs 400 per month",
        "eligibility_text": (
            "1. The applicant should be a permanent resident of Bihar.\n"
            "2. The applicant should be a widow.\n"
            "3. The applicant should be above 40 years of age."
        ),
        "exclusions": None,
        "application_process": "Apply at the block office.",
        "references": [],
        "benefit_type": "Cash",
        "dbt_scheme": True,
        "target_beneficiaries": ["Individual"],
    }
    data.update(overrides)
    return Scheme(**data)


@pytest.fixture()
def seeded(conn) -> sqlite3.Connection:
    """Three schemes with facets, spanning the cases the pre-filter must handle."""
    bihar = make_scheme("bihar-widow", name="Bihar Widow Pension", state="Bihar")
    kerala = make_scheme(
        "kerala-girls", name="Kerala Girl Student Scholarship", state="Kerala",
        eligibility_text="Applicant must be a girl student residing in Kerala.",
    )
    central = make_scheme(
        "central-farmer", name="Central Farmer Income Support", state=None, level="Central",
        eligibility_text="All landholding farmer families across India are eligible.",
    )
    for scheme in (bihar, kerala, central):
        db.upsert_detail(conn, scheme)

    facets = [
        ("bihar-widow", "beneficiaryState", "Bihar"),
        ("bihar-widow", "gender", "Female"),
        ("bihar-widow", "maritalStatus", "Widowed"),
        ("kerala-girls", "beneficiaryState", "Kerala"),
        ("kerala-girls", "gender", "Female"),
        ("kerala-girls", "isStudent", "Yes"),
        ("central-farmer", "beneficiaryState", "All"),
        ("central-farmer", "gender", "All"),
        ("central-farmer", "occupation", "Farmer"),
    ]
    db.replace_facets(conn, facets)
    conn.execute("UPDATE schemes SET age_min = 40, age_max = 100 WHERE slug = 'bihar-widow'")
    conn.commit()
    return conn
