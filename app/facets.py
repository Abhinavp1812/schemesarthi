"""The facet layer: structured eligibility, recovered rather than guessed.

myScheme's own website has a faceted search - "show me schemes for a female SC
farmer in Bihar aged 30". That means the portal already holds a structured
eligibility classification for all ~4,800 schemes. It just never exposes it on a
per-scheme basis; it only lets you filter.

So we invert it. For every value of every facet we ask the search API "which
schemes match?" and record the answer. Union those responses and you have
recovered, per scheme, the government's own structured eligibility tags - with
zero LLM extraction and therefore zero hallucination.

That recovered table does two jobs:
  1. a fast, deterministic pre-filter in front of vector search, and
  2. ground truth for the eval harness.

Design rule: the pre-filter is deliberately recall-oriented. Where the facet
data is coarse (age is only sampled on a grid) or missing, we keep the scheme in
the candidate pool and let the LLM read the real eligibility paragraph. Losing a
scheme here is unrecoverable; passing a spurious one downstream is cheap.
"""

from __future__ import annotations

from app.models import UserProfile

# Facets that actually gate who may apply. `open_value` is the facet value that
# means "no restriction on this dimension".
ELIGIBILITY_FACETS: dict[str, str | None] = {
    "beneficiaryState": "All",
    "gender": "All",
    "caste": "All",
    "residence": "Both",
    "maritalStatus": "All",
    "employmentStatus": "All",
    "occupation": "All",
}

# Yes/No facets. A scheme tagged "Yes" is *restricted* to people with that
# attribute; a scheme tagged "No" places no restriction. We therefore only need
# to crawl the "Yes" set - the "No" set is its exact complement.
BINARY_FACETS: dict[str, str] = {
    "minority": "is_minority",
    "disability": "is_disabled",
    "isBpl": "is_bpl",
    "isGovEmployee": "is_government_employee",
    "isStudent": "is_student",
    "isEconomicDistress": "",  # no direct profile field; kept for transparency
}

# Facets that describe a scheme rather than restrict its audience. Crawled
# because they power browsing, analytics and the /schemes endpoint.
METADATA_FACETS = [
    "schemeCategory",
    "nodalMinistryName",
    "level",
    "benefitTypes",
    "applicationMode",
    "schemeType",
    "dbtScheme",
]

# Ages at which we sample the range facet. Chosen around the thresholds Indian
# schemes actually use (14/18/21 for students, 58/60 for pension, 65/70/80 for
# senior citizens) rather than a uniform grid, so a modest number of queries
# pins down most real boundaries.
AGE_GRID = [0, 5, 10, 14, 16, 18, 21, 25, 30, 35, 40, 45, 50, 55, 58, 60, 65, 70, 75, 80, 100]

# Maps a UserProfile attribute onto the facet whose values it must match.
PROFILE_TO_FACET: dict[str, str] = {
    "state": "beneficiaryState",
    "gender": "gender",
    "caste": "caste",
    "residence": "residence",
    "marital_status": "maritalStatus",
    "employment_status": "employmentStatus",
    "occupation": "occupation",
}


def bracket_age_range(observed: list[int]) -> tuple[int | None, int | None]:
    """Widen a grid observation into a conservative age window.

    We only know the scheme accepts the sampled ages. If it accepts 18 but not
    16, the true lower bound is somewhere in (16, 18] - so we report 16 and keep
    17-year-olds in the candidate pool rather than silently dropping them.
    Returns (None, None) when the scheme accepts every sampled age, i.e. it has
    no age restriction we can detect.
    """
    if not observed:
        return None, None
    observed = sorted(set(observed))
    if observed == AGE_GRID:
        return None, None

    lo = observed[0]
    hi = observed[-1]
    lo_idx = AGE_GRID.index(lo)
    hi_idx = AGE_GRID.index(hi)

    age_min = None if lo_idx == 0 else AGE_GRID[lo_idx - 1]
    age_max = None if hi_idx == len(AGE_GRID) - 1 else AGE_GRID[hi_idx + 1]
    return age_min, age_max


def build_prefilter(profile: UserProfile) -> tuple[str, list, list[str]]:
    """Translate a profile into a SQL WHERE fragment over the facet tables.

    Returns (sql, params, explanations). Every clause is written as
    "no facet row exists for this scheme OR one of them matches", so a scheme
    whose data we never recovered is never excluded on that basis.
    """
    clauses: list[str] = []
    params: list = []
    why: list[str] = []

    for field, identifier in PROFILE_TO_FACET.items():
        value = getattr(profile, field, None)
        if value is None:
            continue
        open_value = ELIGIBILITY_FACETS[identifier]
        accepted = [value] + ([open_value] if open_value else [])
        placeholders = ",".join("?" for _ in accepted)
        clauses.append(
            f"""(
                NOT EXISTS (SELECT 1 FROM scheme_facets f
                            WHERE f.slug = s.slug AND f.identifier = ?)
                OR EXISTS (SELECT 1 FROM scheme_facets f WHERE f.slug = s.slug
                           AND f.identifier = ? AND f.value IN ({placeholders}))
            )"""
        )
        params.extend([identifier, identifier, *accepted])
        why.append(f"{identifier} in {accepted}")

    # Binary facets: exclude a restricted scheme only when the person has
    # explicitly told us they are not in that group.
    #
    # Unknown must mean "keep it". Treating unknown as No looks safer but is
    # not: roughly 900 of 4,800 schemes carry one of these flags, so a user who
    # simply has not mentioned being a student loses every student scheme before
    # the model ever reads a word of them. Recall lost here cannot be recovered
    # downstream, whereas a scheme that survives into the shortlist is handled
    # properly - the eligibility node returns `needs_more_info` and names the
    # missing fact, and the agent can ask for it.
    for identifier, field in BINARY_FACETS.items():
        if not field:
            continue
        if getattr(profile, field, None) is False:
            clauses.append(
                """(NOT EXISTS (SELECT 1 FROM scheme_facets f WHERE f.slug = s.slug
                                AND f.identifier = ? AND f.value = 'Yes'))"""
            )
            params.append(identifier)
            why.append(f"{identifier}=No -> restricted schemes excluded")

    if profile.age is not None:
        clauses.append("(s.age_min IS NULL OR s.age_min <= ?)")
        params.append(profile.age)
        clauses.append("(s.age_max IS NULL OR s.age_max >= ?)")
        params.append(profile.age)
        why.append(f"age {profile.age} within scheme window")

    if profile.disability_percentage is not None:
        clauses.append("(s.disability_pct_min IS NULL OR s.disability_pct_min <= ?)")
        params.append(profile.disability_percentage)
        why.append(f"disability >= {profile.disability_percentage}%")

    sql = " AND ".join(clauses) if clauses else "1=1"
    return sql, params, why
