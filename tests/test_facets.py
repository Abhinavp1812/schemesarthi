"""The pre-filter decides what a citizen is even shown, so its failure mode
matters more than its accuracy: it must never drop a scheme it is unsure about."""

from __future__ import annotations

from app.facets import AGE_GRID, bracket_age_range, build_prefilter
from app.models import UserProfile
from app.rag.retrieve import prefilter_slugs


class TestBracketAgeRange:
    def test_all_grid_points_means_no_restriction(self):
        assert bracket_age_range(list(AGE_GRID)) == (None, None)

    def test_bounds_widen_to_the_neighbouring_grid_point(self):
        # Observed 18..70 only proves eligibility at those samples. The true
        # lower bound sits in (16, 18], so we report 16 and keep 17-year-olds in
        # the pool rather than silently excluding them.
        age_min, age_max = bracket_age_range([18, 21, 25, 30, 35, 40, 45, 50, 55, 58, 60, 65, 70])
        assert age_min == 16
        assert age_max == 75

    def test_open_ended_low_end_stays_open(self):
        age_min, _ = bracket_age_range([0, 5, 10])
        assert age_min is None

    def test_open_ended_high_end_stays_open(self):
        _, age_max = bracket_age_range([80, 100])
        assert age_max is None

    def test_no_observations_means_unconstrained(self):
        assert bracket_age_range([]) == (None, None)

    def test_widening_is_never_narrower_than_observed(self):
        observed = [25, 30, 35]
        age_min, age_max = bracket_age_range(observed)
        assert age_min <= min(observed)
        assert age_max >= max(observed)


class TestPrefilter:
    def test_empty_profile_matches_everything(self):
        sql, params, reasons = build_prefilter(UserProfile())
        assert sql == "1=1"
        assert params == []

    def test_state_filter_admits_nationwide_schemes(self, seeded):
        # A Bihar resident must still see central "All" schemes.
        slugs, _ = prefilter_slugs(seeded, UserProfile(state="Bihar"))
        assert "bihar-widow" in slugs
        assert "central-farmer" in slugs
        assert "kerala-girls" not in slugs

    def test_wrong_state_is_excluded(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(state="Kerala"))
        assert "kerala-girls" in slugs
        assert "bihar-widow" not in slugs

    def test_gender_filter(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(gender="Male"))
        assert "bihar-widow" not in slugs   # tagged Female only
        assert "central-farmer" in slugs    # tagged All

    def test_scheme_with_no_facet_row_is_never_dropped(self, seeded):
        # central-farmer has no `caste` row at all. Missing data must widen the
        # search, not narrow it - a dropped scheme is unrecoverable downstream.
        slugs, _ = prefilter_slugs(seeded, UserProfile(caste="Scheduled Caste (SC)"))
        assert "central-farmer" in slugs

    def test_student_only_scheme_hidden_when_user_says_they_are_not_a_student(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(is_student=False))
        assert "kerala-girls" not in slugs

    def test_student_only_scheme_shown_to_students(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(is_student=True, state="Kerala"))
        assert "kerala-girls" in slugs

    def test_unknown_binary_flag_keeps_the_scheme(self, seeded):
        # Silence is not a "no". Treating unknown as False would strip every
        # student/BPL/disability scheme from anyone who simply had not mentioned
        # it yet - ~900 of 4,800 schemes - and the loss is unrecoverable.
        slugs, _ = prefilter_slugs(seeded, UserProfile(state="Kerala"))
        assert "kerala-girls" in slugs

    def test_age_below_window_is_excluded(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(age=20, state="Bihar"))
        assert "bihar-widow" not in slugs  # window is 40..100

    def test_age_inside_window_is_included(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(age=65, state="Bihar"))
        assert "bihar-widow" in slugs

    def test_null_age_window_means_no_age_restriction(self, seeded):
        slugs, _ = prefilter_slugs(seeded, UserProfile(age=8))
        assert "central-farmer" in slugs

    def test_combined_profile_narrows_correctly(self, seeded):
        slugs, reasons = prefilter_slugs(
            seeded,
            UserProfile(state="Bihar", gender="Female", age=65, is_student=False),
        )
        assert slugs == ["bihar-widow"] or set(slugs) == {"bihar-widow", "central-farmer"}
        assert any("beneficiaryState" in r for r in reasons)


class TestProfileNormalisation:
    def test_state_abbreviations_are_canonicalised(self):
        assert UserProfile(state="up").state == "Uttar Pradesh"
        assert UserProfile(state="MP").state == "Madhya Pradesh"

    def test_city_maps_to_its_state(self):
        assert UserProfile(state="mumbai").state == "Maharashtra"

    def test_occupation_synonyms_are_canonicalised(self):
        assert UserProfile(occupation="kisan").occupation == "Farmer"
        assert UserProfile(occupation="mazdoor").occupation == "Unorganized Worker"

    def test_unknown_values_pass_through_untouched(self):
        assert UserProfile(state="Atlantis").state == "Atlantis"


class TestProfileMerge:
    def test_new_facts_win(self):
        merged = UserProfile(age=20).merge(UserProfile(age=21))
        assert merged.age == 21

    def test_nulls_never_erase_known_facts(self):
        # Turn two says "I'm from Bihar" and mentions nothing else; that must not
        # wipe the age we learned in turn one.
        merged = UserProfile(age=20, gender="Female").merge(UserProfile(state="Bihar"))
        assert merged.age == 20
        assert merged.gender == "Female"
        assert merged.state == "Bihar"
