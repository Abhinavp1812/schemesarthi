"""Build the evaluation set.

The hard part of evaluating this system is not running it - it is getting ground
truth for 4,800 schemes without hand-labelling for a month.

The facet inversion in `app/facets.py` solves that, but it has to be used
carefully or the eval becomes circular. So the split is deliberate:

    ground truth  <- the portal's structured facets   (what the government says)
    prediction    <- the LLM reading eligibility prose (what our agent decides)

The agent's eligibility node never sees a facet. It sees the same paragraph of
official text a citizen would read. So "did the model conclude what the portal's
own classification says?" is a real question, not a tautology.

One more validity guard. A scheme can be tagged `gender=Female` in the facets
while its published text never mentions gender at all. Marking the model wrong
for not divining that would measure the data's silence, not the model. So every
negative case is filtered down to those whose restriction is *discoverable in
the text*, and both numbers get reported.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Literal

from app import db
from app.models import OCCUPATIONS, STATES, UserProfile

# Facets whose values are an exact set membership we can trust as ground truth.
# Deliberately excludes anything sampled on a grid (age, disability percentage),
# where our own data is an approximation.
HARD_FACETS = {
    "beneficiaryState": ("state", "All"),
    "gender": ("gender", "All"),
    "caste": ("caste", "All"),
}
# Facets that also gate eligibility but which we do not use to *generate*
# negatives - either because a scheme's occupation tag is less reliably mirrored
# in its prose, or because the profile field is noisier. They are still enough to
# disqualify a pair from being counted as a positive.
SOFT_FACETS = {
    "occupation": ("occupation", "All"),
    "maritalStatus": ("marital_status", "All"),
    "employmentStatus": ("employment_status", "All"),
    "residence": ("residence", "Both"),
}

HARD_BINARY = {
    "isStudent": "is_student",
    "isBpl": "is_bpl",
    "minority": "is_minority",
    "disability": "is_disabled",
    "isGovEmployee": "is_government_employee",
}

# Words that make a restriction visible in prose. Used only to decide whether a
# case is *fair*, never to decide the label.
GENDER_WORDS = {
    "Female": ["women", "woman", "girl", "female", "widow", "mahila", "bALIKA", "balika",
               "daughter", "mother", "wife", "maternity", "pregnan"],
    "Male": ["men", "man", "boy", "male", "son", "father", "husband"],
    "Transgender": ["transgender", "trans "],
}
CASTE_WORDS = {
    "Scheduled Caste (SC)": ["scheduled caste", "sc/st", "sc / st", " sc ", "(sc)"],
    "Scheduled Tribe (ST)": ["scheduled tribe", "sc/st", "sc / st", " st ", "(st)", "tribal"],
    "Other Backward Class (OBC)": ["backward class", "obc", "other backward"],
    "General": ["general category", "unreserved"],
    "Particularly Vulnerable Tribal Group (PVTG)": ["pvtg", "vulnerable tribal"],
    "De-Notified, Nomadic, and Semi-Nomadic (DNT) communities": ["de-notified", "denotified",
                                                                 "nomadic", "dnt"],
}
BINARY_WORDS = {
    "isStudent": ["student", "studying", "pursuing", "school", "college", "course"],
    "isBpl": ["below poverty line", "bpl"],
    "minority": ["minority", "minorities"],
    "disability": ["disabilit", "disabled", "divyang", "differently abled", "handicap"],
    "isGovEmployee": ["government employee", "govt. employee", "government servant"],
}

# "indeterminate" pairs are dropped: neither a clean negative nor a clean
# positive, so scoring them either way would measure noise.
Label = Literal["contradicted", "compatible", "indeterminate"]


@dataclass
class EvalCase:
    """One (profile, scheme) pair with a facet-derived ground truth label."""

    case_id: str
    profile: dict
    slug: str
    scheme_name: str
    label: Label
    basis: str              # which facet decided it
    evidence: str           # the facet values behind the label
    text_discoverable: bool  # is the restriction visible in the eligibility text?


@dataclass
class RetrievalCase:
    """One profile plus a scheme it is facet-eligible for, and a natural query."""

    case_id: str
    profile: dict
    query: str
    target_slug: str
    target_name: str


@dataclass
class EvalSet:
    profiles: list[dict] = field(default_factory=list)
    eligibility_cases: list[EvalCase] = field(default_factory=list)
    retrieval_cases: list[RetrievalCase] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "profiles": self.profiles,
                "eligibility_cases": [asdict(c) for c in self.eligibility_cases],
                "retrieval_cases": [asdict(c) for c in self.retrieval_cases],
            },
            indent=2,
            ensure_ascii=False,
        )


# --------------------------------------------------------------------------
# Profile sampling
# --------------------------------------------------------------------------

NEEDS = [
    ("scholarship for studies", {"is_student": True}),
    ("pension support in old age", {}),
    ("loan to start a small business", {}),
    ("housing assistance", {}),
    ("health treatment support", {}),
    ("subsidy for farming equipment", {"occupation": "Farmer"}),
    ("skill training and a job", {}),
    ("financial help for my daughter's education", {}),
    ("insurance cover for my family", {}),
    ("support after my husband's death", {"marital_status": "Widowed"}),
]


def sample_profiles(count: int, rng: random.Random) -> list[UserProfile]:
    """Realistic-ish profiles spread across the axes that gate eligibility."""
    profiles: list[UserProfile] = []
    for _ in range(count):
        age = rng.choice([
            rng.randint(6, 17), rng.randint(18, 25), rng.randint(26, 40),
            rng.randint(41, 59), rng.randint(60, 85),
        ])
        need, forced = rng.choice(NEEDS)
        profile = UserProfile(
            age=age,
            gender=rng.choices(["Female", "Male", "Transgender"], weights=[48, 48, 4])[0],
            state=rng.choice(STATES),
            caste=rng.choices(
                ["General", "Other Backward Class (OBC)", "Scheduled Caste (SC)",
                 "Scheduled Tribe (ST)"],
                weights=[30, 35, 22, 13],
            )[0],
            annual_income=rng.choice([None, 60000, 120000, 250000, 500000, 800000]),
            residence=rng.choices(["Rural", "Urban"], weights=[65, 35])[0],
            occupation=rng.choice([None, None, *OCCUPATIONS[:8]]),
            is_student=age <= 25 and rng.random() < 0.5,
            is_bpl=rng.random() < 0.3,
            is_minority=rng.random() < 0.15,
            is_disabled=rng.random() < 0.12,
            is_government_employee=rng.random() < 0.08,
            marital_status=rng.choice(
                ["Never Married", "Married", "Married", "Widowed", None]
            ) if age >= 18 else "Never Married",
            need=need,
        )
        for key, value in forced.items():
            setattr(profile, key, value)
        profiles.append(profile)
    return profiles


# --------------------------------------------------------------------------
# Ground truth from facets
# --------------------------------------------------------------------------

def query_for_target(scheme_row) -> str:
    """A realistic search query for one specific scheme.

    The first version of this eval did the opposite: it picked a *random*
    facet-compatible scheme as the target and used the profile's generic need
    ("pension support in old age") as the query. Recall@10 came out at 2%, which
    measured nothing - a fisheries grant is facet-compatible with half the
    population, and no retrieval system should surface it for "pension".

    A recall test needs a target the query is genuinely about, so the query is
    built from the scheme's own topical metadata: its category and tags, which
    is roughly what a person who knows what they want would type. Note this
    measures *ranking within 4,221 schemes* given a topically-correct query; it
    is not a test of paraphrase robustness.
    """
    try:
        tags = json.loads(scheme_row["tags"] or "[]")
        categories = json.loads(scheme_row["categories"] or "[]")
    except (TypeError, json.JSONDecodeError):
        tags, categories = [], []

    terms: list[str] = []
    for phrase in [*categories[:1], *tags[:5]]:
        for word in re.findall(r"[A-Za-z]+", str(phrase)):
            lowered = word.lower()
            if len(lowered) > 2 and lowered not in terms:
                terms.append(lowered)
    return " ".join(terms[:10])


def _age_discoverable(text: str, age_min: int | None, age_max: int | None) -> bool:
    """Does the eligibility text actually state an age limit near the recovered one?

    Same fairness rule as the other facets: a scheme can be age-restricted in the
    portal's tagging while its prose never mentions age, and the model cannot be
    marked wrong for failing to infer what it was never shown. The recovered
    bounds are widened by one grid step, so anything the text states falls inside
    a small window around them.
    """
    numbers = [int(n) for n in re.findall(r"\b(\d{1,3})\b", text)]
    if not numbers:
        return False
    for bound in (age_min, age_max):
        if bound is None:
            continue
        if any(abs(n - bound) <= 5 for n in numbers if n <= 120):
            return True
    return False


def _text_mentions(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def _state_discoverable(text: str, scheme_states: list[str]) -> bool:
    """Does the eligibility text name the state (or say 'domicile'/'resident')?"""
    low = text.lower()
    if any(s.lower() in low for s in scheme_states if s != "All"):
        return True
    return bool(re.search(r"\b(domicile|permanent resident|native of|resident of)\b", low))


def label_pair(
    profile: UserProfile,
    facets: dict[str, list[str]],
    eligibility_text: str,
    age_window: tuple[int | None, int | None] = (None, None),
) -> tuple[Label, str, str, bool] | None:
    """(label, basis, evidence, text_discoverable) or None if nothing decisive."""
    text = eligibility_text or ""

    for identifier, (field_name, open_value) in HARD_FACETS.items():
        values = facets.get(identifier)
        user_value = getattr(profile, field_name, None)
        if not values or user_value is None:
            continue
        if open_value in values or user_value in values:
            continue
        # The scheme is restricted to a set this person is not in.
        if identifier == "beneficiaryState":
            discoverable = _state_discoverable(text, values)
        elif identifier == "gender":
            discoverable = any(
                _text_mentions(text, GENDER_WORDS.get(v, [])) for v in values
            )
        else:
            discoverable = any(_text_mentions(text, CASTE_WORDS.get(v, [])) for v in values)
        return (
            "contradicted",
            identifier,
            f"scheme allows {values}; person is {user_value!r}",
            discoverable,
        )

    for identifier, field_name in HARD_BINARY.items():
        values = facets.get(identifier) or []
        user_value = getattr(profile, field_name, None)
        if "Yes" in values and user_value is False:
            return (
                "contradicted",
                identifier,
                f"scheme requires {identifier}=Yes; person is {user_value!r}",
                _text_mentions(text, BINARY_WORDS.get(identifier, [])),
            )

    # Nothing we trust as a hard negative contradicts. Before calling this a
    # positive, check the *softer* facets too - occupation, marital status,
    # employment status, residence.
    #
    # This matters more than it looks. An earlier version labelled a pair
    # "compatible" on the strength of three facets alone, which meant a
    # farmers-only scheme shown to a non-farmer counted as a positive, and the
    # model was marked wrong for correctly rejecting it. The apparent
    # "over-cautious" rate was mostly the eval being wrong, not the model.
    for identifier, (field_name, open_value) in SOFT_FACETS.items():
        values = facets.get(identifier)
        user_value = getattr(profile, field_name, None)
        if not values or user_value is None:
            continue
        if open_value not in values and user_value not in values:
            return ("indeterminate", identifier,
                    f"soft facet {identifier} excludes this person", False)

    age_min, age_max = age_window
    if profile.age is not None and (age_min is not None or age_max is not None):
        below = age_min is not None and profile.age < age_min
        above = age_max is not None and profile.age > age_max
        if below or above:
            # A genuine negative, and one the earlier version of this harness
            # threw away. Age was excluded from ground truth because it is
            # sampled on a grid and therefore approximate - but `age_min`/
            # `age_max` are the *widened* bounds, so falling outside them means
            # falling outside the true range too, whatever it is. Dropping these
            # left the eval blind to a whole failure class: manual testing found
            # over-age applicants being waved through at a 45% rate while the
            # headline accuracy looked healthy.
            bound = f"under {age_min}" if below else f"over {age_max}"
            return (
                "contradicted",
                "age-general",
                f"age {profile.age} is {bound}; scheme window {age_min}-{age_max}",
                _age_discoverable(text, age_min, age_max),
            )

    return ("compatible", "none", "no recovered facet contradicts the profile", True)


def build(
    n_profiles: int = 100,
    negatives_per_profile: int = 3,
    positives_per_profile: int = 2,
    seed: int = 20260815,
    conn: sqlite3.Connection | None = None,
) -> EvalSet:
    rng = random.Random(seed)
    owns = conn is None
    conn = conn or db.connect()
    try:
        rows = conn.execute(
            "SELECT slug, name, eligibility_text, age_min, age_max, tags, categories "
            "FROM schemes WHERE retired = 0 AND detail_fetched = 1 "
            "AND eligibility_text IS NOT NULL AND length(eligibility_text) > 80"
        ).fetchall()
        if not rows:
            raise RuntimeError("no schemes with eligibility text; run the crawl first")

        facet_rows = conn.execute("SELECT slug, identifier, value FROM scheme_facets").fetchall()
        if not facet_rows:
            raise RuntimeError(
                "scheme_facets is empty - ground truth needs the facet crawl: "
                "python -m app.ingest.crawl --facets-only"
            )
        facets: dict[str, dict[str, list[str]]] = {}
        for row in facet_rows:
            by_id = facets.setdefault(row["slug"], {})
            by_id.setdefault(row["identifier"], []).append(row["value"])

        schemes = {r["slug"]: r for r in rows}
        slugs = list(schemes)

        profiles = sample_profiles(n_profiles, rng)
        eval_set = EvalSet(profiles=[p.model_dump() for p in profiles])

        for pi, profile in enumerate(profiles):
            # Negatives are bucketed by which facet decided them, then drawn
            # round-robin. Taking simply the first N found makes the eval far
            # less informative: `beneficiaryState` is checked first and matches
            # ~35 of 36 states, so every negative would be a wrong-state case and
            # the per-basis accuracy table would say nothing about gender, caste
            # or the binary restrictions.
            by_basis: dict[str, list[EvalCase]] = {}
            positives: list[EvalCase] = []
            # Sample rather than scan all 4,800 per profile; we only need a few
            # decisive cases each and the pool is large.
            for slug in rng.sample(slugs, min(len(slugs), 600)):
                if len(positives) >= positives_per_profile and sum(
                    len(v) for v in by_basis.values()
                ) >= negatives_per_profile * 4:
                    break
                scheme = schemes[slug]
                labelled = label_pair(
                    profile,
                    facets.get(slug, {}),
                    scheme["eligibility_text"],
                    (scheme["age_min"], scheme["age_max"]),
                )
                if labelled is None or labelled[0] == "indeterminate":
                    continue
                label, basis, evidence, discoverable = labelled
                case = EvalCase(
                    case_id=f"p{pi:03d}-{slug}",
                    profile=profile.model_dump(),
                    slug=slug,
                    scheme_name=scheme["name"],
                    label=label,
                    basis=basis,
                    evidence=evidence,
                    text_discoverable=discoverable,
                )
                if label == "contradicted":
                    by_basis.setdefault(basis, []).append(case)
                elif label == "compatible" and len(positives) < positives_per_profile:
                    positives.append(case)

            # Draw round-robin, rarest basis first. Without the ordering the set
            # is ~70% wrong-state cases simply because almost every scheme is
            # restricted to some other state - and those are the easy ones. The
            # per-basis accuracy table is the diagnostic that matters, so the
            # thin dimensions (age, caste, minority) need enough cases to say
            # anything, even though that makes the overall mix unrepresentative
            # of what a real user hits.
            negatives: list[EvalCase] = []
            buckets = [list(v) for v in by_basis.values()]
            rng.shuffle(buckets)                       # break ties unpredictably
            buckets.sort(key=len)                      # then rarest first
            while buckets and len(negatives) < negatives_per_profile:
                for bucket in list(buckets):
                    if len(negatives) >= negatives_per_profile:
                        break
                    if bucket:
                        negatives.append(bucket.pop(0))
                    else:
                        buckets.remove(bucket)

            eval_set.eligibility_cases.extend(negatives + positives)

            # A retrieval case needs a target the person could plausibly get AND
            # a query that is actually about it - see query_for_target.
            for target in positives:
                query = query_for_target(schemes[target.slug])
                if not query:
                    continue
                eval_set.retrieval_cases.append(
                    RetrievalCase(
                        case_id=f"r{pi:03d}-{target.slug}",
                        profile=profile.model_dump(),
                        query=query,
                        target_slug=target.slug,
                        target_name=target.scheme_name,
                    )
                )
        return eval_set
    finally:
        if owns:
            conn.close()
