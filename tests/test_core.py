"""Offline tests: no network, no API key, no crawled data.  Run:  venv/Scripts/python -m pytest -q

Each test pins down a decision that was made for a reason, so nobody "simplifies"
it away later without the test explaining why it exists.
"""

import sqlite3

import pytest

from app import db
from app.clean import clean_text, summary_from_hit
from app.facets import AGE_GRID, Profile, age_is_uncertain, age_window, prefilter_sql
from app.prompts import detect_language
from app.search import rrf


# --- age windows: widen, never narrow --------------------------------------

def test_age_window_widens_to_the_previous_grid_point():
    # Seen at 18..40 but not at 16 or 45: true limits are somewhere in (16,18] and [40,45).
    assert age_window([18, 21, 25, 30, 35, 40]) == (16, 45)


def test_age_window_open_when_seen_at_every_age():
    assert age_window(AGE_GRID) == (None, None)


def test_age_window_open_ended_at_the_grid_edges():
    assert age_window([60, 65, 70, 75, 80, 100]) == (58, None)


# --- the pre-filter: unknown never excludes --------------------------------

@pytest.fixture
def mini_db():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(db.SCHEMA)
    rows = [("bihar-widow", "Bihar", None, None), ("central-open", None, None, None),
            ("ladakh-no-facet", "Ladakh", None, None), ("youth", None, 16, 45)]
    for slug, state, lo, hi in rows:
        conn.execute("INSERT INTO schemes (slug, name, state, age_min, age_max) VALUES (?,?,?,?,?)",
                     (slug, slug, state, lo, hi))
    conn.executemany("INSERT INTO scheme_facets VALUES (?,?,?)", [
        ("bihar-widow", "beneficiaryState", "Bihar"), ("bihar-widow", "gender", "Female"),
        ("central-open", "beneficiaryState", "All"), ("youth", "beneficiaryState", "All"),
        ("youth", "isStudent", "Yes"),
    ])
    return conn


def kept(conn, profile: Profile) -> set[str]:
    where, params, _ = prefilter_sql(profile)
    return {r["slug"] for r in conn.execute(f"SELECT s.slug FROM schemes s WHERE {where}", params)}


def test_empty_profile_keeps_everything(mini_db):
    assert kept(mini_db, Profile()) == {"bihar-widow", "central-open", "ladakh-no-facet", "youth"}


def test_wrong_state_and_gender_are_removed(mini_db):
    assert "bihar-widow" not in kept(mini_db, Profile(state="Kerala"))
    assert "bihar-widow" not in kept(mini_db, Profile(state="Bihar", gender="Male"))
    assert "bihar-widow" in kept(mini_db, Profile(state="Bihar", gender="Female"))


def test_state_backstop_for_schemes_without_a_state_facet(mini_db):
    # Regression: a Bihar widow was shown a Ladakh pension, because Ladakh has no
    # state facet upstream and "unknown never excludes" kept it.
    assert "ladakh-no-facet" not in kept(mini_db, Profile(state="Bihar"))
    assert "ladakh-no-facet" in kept(mini_db, Profile(state="Ladakh"))


def test_unknown_student_status_keeps_student_schemes(mini_db):
    assert "youth" in kept(mini_db, Profile())                     # not mentioned -> keep
    assert "youth" not in kept(mini_db, Profile(is_student=False))  # said "no" -> remove


def test_age_outside_window_is_removed(mini_db):
    assert "youth" in kept(mini_db, Profile(age=30))
    assert "youth" not in kept(mini_db, Profile(age=62))


def test_age_equal_to_stored_bound_is_removed(mini_db):
    # Regression found by the eval: the stored bound is an age the portal said
    # NO to, so a 16-year-old against a stored minimum of 16 must be excluded.
    assert "youth" not in kept(mini_db, Profile(age=16))
    assert "youth" not in kept(mini_db, Profile(age=45))


def test_age_in_the_unsampled_gap_is_uncertain():
    # absent at 16, present from 18: a 17-year-old is in the gap
    assert age_is_uncertain(17, 16, 45)
    assert not age_is_uncertain(18, 16, 45)
    assert age_is_uncertain(42, 16, 45)        # present up to 40, absent at 45
    assert not age_is_uncertain(30, None, None)


def test_an_amount_must_come_from_that_schemes_own_text():
    from app.agent import grounded
    kisan = "Rs. 6,000 per year in three equal instalments of Rs. 2000"
    kvp = "The deposit doubles in 115 months. Minimum deposit Rs. 1000."
    assert grounded("₹6,000 saal ka, ₹2,000 har 4 mahine", kisan + " 4")
    # Regression: PM-KISAN's amount was written next to Kisan Vikas Patra.
    assert not grounded("₹6,000 saal ka sahayata", kvp)
    assert grounded("Savings certificate, money doubles", kvp)      # no number -> fine


def test_ungrounded_sentences_are_dropped():
    from app.agent import drop_ungrounded_sentences
    out = drop_ungrounded_sentences("Good news! You get Rs 9,999 a month. 3 more need a detail.",
                                    "Rs. 400 per month")
    assert out == "Good news! 3 more need a detail."


def test_other_facts_dont_repeat_profile_fields():
    from app.agent import redundant_fact
    p = {"age": 50, "state": "Uttar Pradesh", "occupation": "Farmer", "is_bpl": True}
    assert redundant_fact("age 50", p)
    assert redundant_fact("resident of Uttar Pradesh", p)
    assert not redundant_fact("owns 2 acres of land", p)
    assert not redundant_fact("father works in a jute mill near the river in Kanpur", p)


# --- "tell me about X": strict name lookup ---------------------------------

def test_name_lookup_needs_every_word(monkeypatch, tmp_path):
    from app import config
    from app import search as search_mod
    from app.index import INDEX_SCHEMA
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    conn.executescript(db.SCHEMA)
    conn.executescript(INDEX_SCHEMA)
    for slug, name in [("pmkisan", "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)"),
                       ("ksy", "Kisan Samriddhi Yojana")]:
        conn.execute("INSERT INTO schemes (slug, name) VALUES (?, ?)", (slug, name))
        conn.execute("INSERT INTO schemes_fts (slug, name, body) VALUES (?, ?, '')", (slug, name))
    conn.commit()
    conn.close()
    monkeypatch.setattr(config, "DB_PATH", path)
    assert search_mod.find_by_name("PM Kisan")["slug"] == "pmkisan"
    # Regression: "Sukanya Samriddhi" isn't on myScheme; a loose match returned
    # "Kisan Samriddhi Yojana". Not having it beats explaining the wrong scheme.
    assert search_mod.find_by_name("Sukanya Samriddhi") is None


# --- fusion ----------------------------------------------------------------

def test_rrf_rewards_agreement_between_lists():
    fused = dict(rrf(["a", "b", "c"], ["b", "c", "a"]))
    assert max(fused, key=fused.get) == "b"      # 2nd + 1st beats 1st + 3rd


def test_rrf_ignores_raw_scores_entirely():
    assert rrf(["x", "y"]) == rrf(["x", "y"], [])


# --- change detection ------------------------------------------------------

def test_content_hash_stable_and_sensitive():
    a = {"eligibility_text": "Age 18-40", "benefits": "Rs 1000"}
    assert db.content_hash(a) == db.content_hash(dict(a))
    assert db.content_hash(a) != db.content_hash({**a, "eligibility_text": "Age 18-45"})


# --- follow-up questions: the model proposes, code decides -----------------

def _q(fact, settles, options=("Haan", "Nahi")):
    from app.agent import FollowUp
    return FollowUp(fact=fact, question=f"{fact}?", options=list(options), settles=settles)


def test_questions_that_settle_more_schemes_go_first():
    from app.agent import pick_questions
    picked = pick_questions([_q("BPL card", [1]), _q("class 12 percentage", [1, 2, 3])], 3, [])
    assert [q["fact"] for q in picked] == ["class 12 percentage", "BPL card"]


def test_questions_settling_no_real_maybe_are_dropped():
    from app.agent import pick_questions
    # #7 doesn't exist (only 2 maybes) -> the question decides nothing real
    assert pick_questions([_q("land owned", [7]), _q("income", [])], 2, []) == []


def test_never_ask_the_same_fact_twice():
    from app.agent import pick_questions
    picked = pick_questions([_q("Family Income", [1]), _q("family income", [2]), _q("caste", [1])],
                            2, ["caste"])
    assert [q["fact"] for q in picked] == ["Family Income"]


def test_at_most_three_questions():
    from app.agent import pick_questions
    assert len(pick_questions([_q(f"fact {i}", [1]) for i in range(6)], 1, [])) == 3


# --- cleaning + language ---------------------------------------------------

def test_clean_text_unescapes_twice_and_drops_tags():
    assert clean_text("The scheme&amp;quot; PKS&amp;quot;<br>is open") == 'The scheme" PKS"\nis open'


def test_all_india_is_not_a_state():
    hit = {"fields": {"slug": "x", "schemeName": " X ", "beneficiaryState": ["All"]}}
    assert summary_from_hit(hit)["state"] is None
    assert summary_from_hit(hit)["name"] == "X"


@pytest.mark.parametrize("msg, lang", [
    ("I am a 62 year old widow", "English"),
    ("meri beti 19 saal ki hai", "Hinglish"),
    ("हरियाणा का किसान हूँ", "Hindi"),
    ("namaste", "Hinglish"),                     # one marker is enough in a short greeting
    ("PM Kisan yojana details for my father", "English"),   # ...but not in a sentence
])
def test_reply_language_is_a_rule(msg, lang):
    assert detect_language(msg).startswith(lang)
