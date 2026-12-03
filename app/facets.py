"""Phase 3 - the big idea: recover eligibility WITHOUT an LLM.

myscheme.gov.in lets you FILTER schemes by state, gender, caste, age... So the
portal already knows, for every scheme, who it is for. It just never shows that
per scheme. We invert the search: for every facet value ask "which schemes
match?" and write down the answer.

    gender = Female   -> 790 slugs   -> 790 rows ("<slug>", "gender", "Female")
    caste  = ST       -> 341 slugs   -> ...

Union all of that = the government's own eligibility tags, per scheme, with
zero hallucination. It does two jobs later:
  1. a SQL pre-filter in front of search (Phase 4)
  2. ground truth for the evaluation (Phase 7)

Rule we never break: UNKNOWN NEVER EXCLUDES. If the user hasn't told us
something, or a scheme has no facet data, the scheme stays in. Dropping a
scheme here can never be undone later; keeping a wrong one is cheap, because
the LLM eligibility check rejects it.
"""

from pydantic import BaseModel

# Facets that decide WHO may apply. The value is the facet's "no restriction"
# label: a scheme tagged gender=All is open to everyone.
ELIGIBILITY_FACETS: dict[str, str] = {
    "beneficiaryState": "All",
    "gender": "All",
    "caste": "All",
    "residence": "Both",
    "maritalStatus": "All",
    "employmentStatus": "All",
    "occupation": "All",
}

# Yes/No facets. "Yes" means the scheme is ONLY for that group (e.g. students).
# We only crawl the "Yes" list: the "No" list is simply everything else.
BINARY_FACETS: dict[str, str] = {
    "minority": "is_minority",
    "disability": "is_disabled",
    "isBpl": "is_bpl",
    "isGovEmployee": "is_government_employee",
    "isStudent": "is_student",
}

# Describe a scheme rather than restrict it. Useful for browsing / analytics.
METADATA_FACETS = ["schemeCategory", "level", "benefitTypes", "schemeType"]

# Age is a RANGE facet: you ask "schemes open to a 25-year-old?". We can't ask
# every age, so we sample ages around the thresholds Indian schemes actually
# use (18/21 for students, 58/60 for pension, 60/65/70/80 for seniors).
AGE_GRID = [0, 5, 10, 14, 16, 18, 21, 25, 30, 35, 40, 45, 50, 55, 58, 60, 65, 70, 75, 80, 100]


def age_window(seen_at: list[int]) -> tuple[int | None, int | None]:
    """Turn "this scheme appeared at ages 18..70" into a SAFE (min, max).

    If a scheme shows up at 18 but not at 16, its real minimum is 17 or 18. We
    don't know which, so we store 16: a 17-year-old is kept and the LLM reads
    the exact rule from the text. Too wide is fine; too narrow loses people.
    Returns (None, None) when the scheme appears at every sampled age.
    """
    ages = sorted(set(seen_at))
    if not ages or ages == AGE_GRID:
        return None, None
    lo, hi = AGE_GRID.index(ages[0]), AGE_GRID.index(ages[-1])
    age_min = None if lo == 0 else AGE_GRID[lo - 1]
    age_max = None if hi == len(AGE_GRID) - 1 else AGE_GRID[hi + 1]
    return age_min, age_max


def age_is_uncertain(age: int | None, age_min: int | None, age_max: int | None) -> bool:
    """True when `age` falls between a stored bound and the first age the portal
    actually confirmed - e.g. 17 for a scheme absent at 16 but present at 18.
    The real limit is somewhere in that gap, so nobody there gets a confident yes."""
    if age is None:
        return False
    if age_min is not None and age_min in AGE_GRID[:-1]:
        if age < AGE_GRID[AGE_GRID.index(age_min) + 1]:
            return True
    if age_max is not None and age_max in AGE_GRID[1:]:
        if age > AGE_GRID[AGE_GRID.index(age_max) - 1]:
            return True
    return False


class Profile(BaseModel):
    """What we know about the person. None = not told yet (never means "no")."""
    age: int | None = None
    gender: str | None = None             # "Male" / "Female" / "Transgender"
    state: str | None = None              # full name, e.g. "Uttar Pradesh"
    caste: str | None = None              # e.g. "Scheduled Caste (SC)"
    residence: str | None = None          # "Urban" / "Rural"
    marital_status: str | None = None
    employment_status: str | None = None
    occupation: str | None = None
    is_student: bool | None = None
    is_bpl: bool | None = None
    is_disabled: bool | None = None
    is_minority: bool | None = None
    is_government_employee: bool | None = None
    disability_percentage: int | None = None


PROFILE_FIELD_TO_FACET = {
    "state": "beneficiaryState",
    "gender": "gender",
    "caste": "caste",
    "residence": "residence",
    "marital_status": "maritalStatus",
    "employment_status": "employmentStatus",
    "occupation": "occupation",
}


def prefilter_sql(p: Profile) -> tuple[str, list, list[str]]:
    """Profile -> SQL WHERE clause over schemes `s`. Returns (sql, params, reasons).

    Each rule reads: "this scheme has NO data for the facet, OR it accepts the
    user's value (or 'All')". The first half is "unknown never excludes".
    """
    sql, params, why = [], [], []

    for field, facet in PROFILE_FIELD_TO_FACET.items():
        value = getattr(p, field)
        if value is None:
            continue                                   # user didn't say -> no filter
        accepted = [value, ELIGIBILITY_FACETS[facet]]  # their value, or "open to all"
        sql.append(f"""(
            NOT EXISTS (SELECT 1 FROM scheme_facets f
                        WHERE f.slug = s.slug AND f.identifier = ?)
            OR EXISTS (SELECT 1 FROM scheme_facets f
                       WHERE f.slug = s.slug AND f.identifier = ? AND f.value IN (?, ?)))""")
        params += [facet, facet, *accepted]
        why.append(f"{facet} in {accepted}")

    # Backstop for state. Some schemes carry NO state facet at all (Ladakh is
    # missing from the portal's state filter), so the rule above keeps them for
    # everyone - a Bihar widow was shown a Ladakh pension. But the scheme's own
    # record still names its state, and that is known data, not "unknown".
    if p.state is not None:
        sql.append("""(EXISTS (SELECT 1 FROM scheme_facets f WHERE f.slug = s.slug
                               AND f.identifier = 'beneficiaryState')
                       OR s.state IS NULL OR s.state = ?)""")
        params.append(p.state)

    # "Only for students" schemes are removed only if the user said "I am NOT a
    # student". Not mentioning it is not the same as no.
    for facet, field in BINARY_FACETS.items():
        if getattr(p, field) is False:
            sql.append("""(NOT EXISTS (SELECT 1 FROM scheme_facets f
                           WHERE f.slug = s.slug AND f.identifier = ? AND f.value = 'Yes'))""")
            params.append(facet)
            why.append(f"{facet}=No -> '{facet}-only' schemes removed")

    if p.age is not None:
        # STRICT comparison. A stored bound is a grid age where we asked the
        # portal and it said "not this scheme". A 16-year-old against a stored
        # minimum of 16 is therefore a known no. (It used to be <=, and the eval
        # caught 16-year-olds being told they qualified for adult-only schemes
        # whose text never mentions age.)
        sql.append("(s.age_min IS NULL OR s.age_min < ?) AND (s.age_max IS NULL OR s.age_max > ?)")
        params += [p.age, p.age]
        why.append(f"age {p.age} inside the scheme's age window")

    if p.disability_percentage is not None:
        sql.append("(s.disability_pct_min IS NULL OR s.disability_pct_min <= ?)")
        params.append(p.disability_percentage)
        why.append(f"disability {p.disability_percentage}% meets the minimum")

    return (" AND ".join(sql) or "1=1"), params, why
