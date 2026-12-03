"""Phase 7 - measure the system instead of trusting it.  Run:

    venv/Scripts/python -m eval.run_eval                       # full run (~$1-2 of Azure credit)
    venv/Scripts/python -m eval.run_eval --retrieval 20 --eligibility 40   # quick pass

Writes eval/report.md and eval/results.json.

Where does "the right answer" come from, without hand-labelling for a month?
From the FACETS we recovered in Phase 3. The portal itself says "this scheme
is for Female / Bihar / SC / age 18-40". The model never sees those tags - it
only reads the eligibility prose - so "does the model agree with the
government's own classification?" is a real test, not a tautology.

TEST 1 - RETRIEVAL. For a scheme, build a profile that fits it, and a search
query the way a citizen would phrase the need (an LLM writes it and is told NOT
to use the scheme's name). Did the scheme come back in the top 10?
Measured four ways, so each part's contribution is a number, not a claim:
dense only / BM25 only / hybrid without the pre-filter / full system.

TEST 2 - ELIGIBILITY. Pairs whose answer is known from the facets:
  NEGATIVES: the profile breaks exactly ONE hard facet (wrong state, a man for
             a women-only scheme, General for an SC/ST-only scheme, too old,
             too young). Correct answer: not_eligible.
  POSITIVES: the profile breaks no facet. Facets don't cover income etc., so
             "eligible" OR "needs_more_info" are both accepted.
Headline metric: FALSE-ELIGIBLE RATE = negatives the system called "eligible".
Saying "need more info" costs a citizen one question. Saying "yes" wrongly
costs them a bus fare and a wasted day at an office.
"""

import argparse
import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from app import db, llm
from app.agent import judge
from app.facets import Profile, prefilter_sql
from app.search import search

OUT = Path(__file__).parent
SEED = 7                  # same seed = same test set every run, so a change in numbers is a change in the system
OPEN = {"All", "Both"}
STATES = ["Uttar Pradesh", "Bihar", "Maharashtra", "Tamil Nadu", "Gujarat", "Rajasthan",
          "Karnataka", "West Bengal", "Madhya Pradesh", "Kerala", "Odisha", "Haryana"]


# --- loading ---------------------------------------------------------------

def load_schemes() -> dict[str, dict]:
    with db.session() as conn:
        rows = {r["slug"]: dict(r) for r in conn.execute(
            "SELECT * FROM schemes WHERE has_detail=1 AND eligibility_text IS NOT NULL "
            "AND length(eligibility_text) > 40")}
        for f in conn.execute("SELECT slug, identifier, value FROM scheme_facets"):
            if f["slug"] in rows:
                rows[f["slug"]].setdefault("facets", defaultdict(set))[f["identifier"]].add(f["value"])
    for r in rows.values():
        r.setdefault("facets", defaultdict(set))
    return rows


def specific(s: dict, facet: str) -> list[str]:
    """Facet values that RESTRICT (i.e. not 'All'), or [] if the scheme is open."""
    values = s["facets"].get(facet, set())
    return [] if (not values or values & OPEN) else sorted(values)


def fitting_profile(s: dict, rng: random.Random) -> dict:
    """A profile that breaks none of the scheme's facets."""
    states = specific(s, "beneficiaryState")
    p = {"state": rng.choice(states) if states else (s["state"] or rng.choice(STATES))}
    genders = specific(s, "gender")
    p["gender"] = rng.choice(genders) if genders else rng.choice(["Male", "Female"])
    lo, hi = s["age_min"], s["age_max"]
    p["age"] = ((lo if lo is not None else 18) + (hi if hi is not None else 70)) // 2
    for facet, field in [("caste", "caste"), ("occupation", "occupation"),
                         ("maritalStatus", "marital_status"), ("residence", "residence"),
                         ("employmentStatus", "employment_status")]:
        vals = specific(s, facet)
        if vals:
            p[field] = rng.choice(vals)
    for facet, field in [("isStudent", "is_student"), ("isBpl", "is_bpl"),
                         ("disability", "is_disabled"), ("minority", "is_minority"),
                         ("isGovEmployee", "is_government_employee")]:
        if "Yes" in s["facets"].get(facet, set()):
            p[field] = True
    if p.get("is_disabled"):
        p["disability_percentage"] = 60
    return p


# Does the eligibility TEXT itself state the restriction? If the portal tags a
# scheme women-only but the text never says so, no reader could know. Reported
# separately so the data's silence isn't counted as the model's mistake.
_TEXT_CUES = {
    "state": None,   # always shown to the model ("Applies to: <state>")
    "gender": r"\b(wom[ae]n|female|girl|widow|mother|daughter|men|male|boy)\b",
    "caste": r"\b(scheduled|sc|st|obc|tribe|caste|dalit)\b",
    # an actual age limit, not "2 years of registration"
    "age_high": r"\b(age|aged)\b|\d{1,3}\s*(years?|yrs?)\s*(of age|old)|\b(between|above|below|under|over|up ?to|minimum|maximum)\s+(the age of\s+)?\d{1,3}\s*(years?|yrs?)",
}
_TEXT_CUES["age_low"] = _TEXT_CUES["age_high"]


def text_states_it(kind: str, s: dict) -> bool:
    cue = _TEXT_CUES[kind]
    return True if cue is None else bool(re.search(cue, (s["eligibility_text"] or "").lower()))


def negatives(schemes: dict, rng: random.Random, n: int) -> list[dict]:
    """Each case breaks exactly one facet; everything else fits."""
    pools = defaultdict(list)
    for s in schemes.values():
        base = fitting_profile(s, rng)
        if specific(s, "beneficiaryState"):
            wrong = rng.choice([x for x in STATES if x not in specific(s, "beneficiaryState")])
            pools["state"].append((s, {**base, "state": wrong}))
        g = specific(s, "gender")
        if g == ["Female"]:
            pools["gender"].append((s, {**base, "gender": "Male"}))
        c = specific(s, "caste")
        if c and "General" not in c:
            pools["caste"].append((s, {**base, "caste": "General"}))
        if s["age_max"] is not None and s["age_max"] <= 80:
            pools["age_high"].append((s, {**base, "age": s["age_max"]}))   # stored max is already past the true max
        if s["age_min"] is not None and s["age_min"] >= 10:
            pools["age_low"].append((s, {**base, "age": s["age_min"]}))    # stored min is already below the true min
    per_kind = max(1, n // len(pools))
    cases = []
    for kind, pool in pools.items():
        for s, p in rng.sample(pool, min(per_kind, len(pool))):
            cases.append({"slug": s["slug"], "kind": kind, "profile": p, "expected": "not_eligible",
                          "text_states_it": text_states_it(kind, s)})
    return cases


def positives(schemes: dict, rng: random.Random, n: int) -> list[dict]:
    return [{"slug": s["slug"], "kind": "fits_all_facets", "profile": fitting_profile(s, rng),
             "expected": "eligible_or_needs_more_info", "text_states_it": True}
            for s in rng.sample(list(schemes.values()), n)]


# --- test 1: retrieval -----------------------------------------------------

class Query(BaseModel):
    query: str


QUERY_PROMPT = """You write the search query a citizen would type to find help like this \
scheme provides. 5-12 English words describing THEIR NEED and situation. You must NOT use the \
scheme's name, any acronym, or any state/place name. Plain words, like a real person."""


def run_retrieval(schemes: dict, rng: random.Random, n: int) -> dict:
    sample = rng.sample(list(schemes.values()), n)

    def make(s):
        q = llm.structured(Query, QUERY_PROMPT,
                           f"Scheme: {s['name']}\nAbout: {(s['brief_description'] or '')[:400]}\n"
                           f"Benefits: {(s['benefits'] or '')[:400]}", effort="minimal").query
        return {"slug": s["slug"], "name": s["name"], "query": q,
                "profile": fitting_profile(s, random.Random(s["slug"]))}

    with ThreadPoolExecutor(8) as pool:
        cases = list(pool.map(make, sample))

    configs = {"dense only": ("meaning", False), "BM25 only": ("keyword", False),
               "hybrid, no pre-filter": ("hybrid", False), "full system": ("hybrid", True)}
    results, pools = {}, []
    for label, (mode, use_filter) in configs.items():
        hits = 0
        for c in cases:
            r = search(c["query"], Profile(**c["profile"]), top_k=10, mode=mode, use_filter=use_filter)
            found = c["slug"] in [x["slug"] for x in r["results"]]
            hits += found
            c.setdefault("found", {})[label] = found
            if label == "full system":
                pools.append(r["pool_size"])
        results[label] = round(100 * hits / len(cases), 1)
    return {"recall_at_10": results, "mean_pool": round(sum(pools) / len(pools)), "cases": cases}


# --- test 2: eligibility ---------------------------------------------------

def filtered_out(profile: dict, slug: str) -> bool:
    """Would the SQL pre-filter have hidden this scheme from this person?"""
    where, params, _ = prefilter_sql(Profile(**profile))
    with db.session() as conn:
        return conn.execute(f"SELECT 1 FROM schemes s WHERE s.slug = ? AND {where}",
                            [slug, *params]).fetchone() is None


def run_eligibility(schemes: dict, rng: random.Random, n: int) -> dict:
    cases = negatives(schemes, rng, int(n * 0.6)) + positives(schemes, rng, int(n * 0.4))

    def run(c):
        hidden = filtered_out(c["profile"], c["slug"])
        try:
            v = judge(c["profile"], schemes[c["slug"]])
            got = v.status
            return {**c, "got": got, "reason": v.reason, "filtered": hidden,
                    # what a USER experiences: hidden by the filter = never offered
                    "system": "not_eligible" if hidden else got}
        except Exception as exc:
            return {**c, "got": "error", "system": "error", "reason": str(exc)[:200], "filtered": hidden}

    t = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(run, cases))
    secs = time.perf_counter() - t

    neg = [c for c in done if c["expected"] == "not_eligible" and c["got"] != "error"]
    pos = [c for c in done if c["expected"] != "not_eligible" and c["got"] != "error"]
    pct = lambda part, whole: round(100 * len(part) / len(whole), 1) if whole else None
    by_kind = {}
    for kind in sorted({c["kind"] for c in neg}):
        k = [c for c in neg if c["kind"] == kind]
        by_kind[kind] = {"cases": len(k), "correctly_rejected": pct([c for c in k if c["got"] == "not_eligible"], k),
                         "false_eligible": pct([c for c in k if c["got"] == "eligible"], k)}
    neg_text = [c for c in neg if c["text_states_it"]]
    for kind, row in by_kind.items():
        k = [c for c in neg if c["kind"] == kind]
        row["text_states_it"] = sum(c["text_states_it"] for c in k)
        row["system_false_eligible"] = pct([c for c in k if c["system"] == "eligible"], k)
    return {
        "cases": len(done), "errors": sum(c["got"] == "error" for c in done), "seconds": round(secs),
        # the LLM alone, reading only the text (the safety net when facet data is missing)
        "false_eligible_rate": pct([c for c in neg if c["got"] == "eligible"], neg),
        "false_eligible_count": f"{sum(c['got'] == 'eligible' for c in neg)} of {len(neg)}",
        "correctly_rejected_all": pct([c for c in neg if c["got"] == "not_eligible"], neg),
        "correctly_rejected_text_states_it": pct([c for c in neg_text if c["got"] == "not_eligible"], neg_text),
        "text_states_it_count": len(neg_text),
        # the whole system: pre-filter + LLM, i.e. what a user actually sees
        "system_false_eligible_rate": pct([c for c in neg if c["system"] == "eligible"], neg),
        "system_false_eligible_count": f"{sum(c['system'] == 'eligible' for c in neg)} of {len(neg)}",
        "by_kind": by_kind,
        "positives_rejected": pct([c for c in pos if c["got"] == "not_eligible"], pos),
        "positives_hidden_by_filter": pct([c for c in pos if c["filtered"]], pos),
        "detail": done,
    }


# --- report ----------------------------------------------------------------

def write_report(ret: dict, eli: dict) -> None:
    r = ret["recall_at_10"]
    lines = [
        "# SchemeSarthi (rebuild) - evaluation report", "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Seed {SEED}. Model: gpt-5-mini (Azure), "
        "eligibility judged one scheme per call at low reasoning effort.", "",
        "## 1. Retrieval: recall@10", "",
        f"{len(ret['cases'])} schemes. The query is written by an LLM told NOT to use the scheme's name, "
        "acronym or state, so this tests paraphrase, not name lookup.", "",
        "| Configuration | recall@10 |", "|---|---|",
        *[f"| {k} | {'**' if k == 'full system' else ''}{v}%{'**' if k == 'full system' else ''} |" for k, v in r.items()],
        "", f"Mean candidate pool after the pre-filter: **{ret['mean_pool']:,}** of 4,771 schemes "
        f"({4771 / max(ret['mean_pool'], 1):.0f}x smaller search space).", "",
        "## 2. Eligibility", "",
        f"{eli['cases']} labelled (profile, scheme) pairs, {eli['errors']} call errors, {eli['seconds']}s wall clock.", "",
        "Two views. **Whole system** = SQL pre-filter + LLM, i.e. what a user sees. **LLM alone** = the "
        "examiner reading only the eligibility text, which is the safety net for schemes whose facet data is missing.", "",
        "| Metric | Value |", "|---|---|",
        f"| **False-eligible rate, whole system** (told a demonstrably ineligible person yes) | **{eli['system_false_eligible_rate']}%** ({eli['system_false_eligible_count']}) |",
        f"| False-eligible rate, LLM alone | {eli['false_eligible_rate']}% ({eli['false_eligible_count']}) |",
        f"| LLM alone: correctly rejected, restriction stated in the text ({eli['text_states_it_count']} cases) | {eli['correctly_rejected_text_states_it']}% |",
        f"| LLM alone: correctly rejected, all hard negatives (incl. text silent) | {eli['correctly_rejected_all']}% |",
        f"| Facet-compatible pairs answered not_eligible (over-caution, upper bound) | {eli['positives_rejected']}% |",
        f"| Facet-compatible pairs wrongly hidden by the pre-filter | {eli['positives_hidden_by_filter']}% |",
        "", "| Rejection basis | Cases | Text states it | LLM: correctly rejected | LLM: false eligible | System: false eligible |",
        "|---|---|---|---|---|---|",
        *[f"| {k} | {v['cases']} | {v['text_states_it']} | {v['correctly_rejected']}% | {v['false_eligible']}% | {v['system_false_eligible']}% |"
          for k, v in eli["by_kind"].items()],
        "", "Age is the weak spot for the LLM alone, and the reason is in the data: most scheme texts never "
        "mention an age limit. The portal's age facet does, which is why age is enforced in code (strict SQL "
        "bounds + a deterministic guard in `agent.judge`) rather than left to the model.",
        "", "## Caveats", "",
        "- Ground truth is the portal's facet classification, not the statute. Where the portal is wrong, the eval inherits it.",
        "- A *compatible* pair only means no facet contradicts the profile. Facets don't encode income, land or "
        "documents, so many compatible pairs are genuinely not eligible; the over-caution number is an upper bound.",
        "- Age negatives use the widened age window from Phase 3, so the test age is past the true limit by construction.",
        "- Queries are LLM-written. Real citizens are messier; this is a floor on difficulty, not a ceiling.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", type=int, default=100)
    ap.add_argument("--eligibility", type=int, default=200)
    args = ap.parse_args()
    schemes = load_schemes()
    print(f"{len(schemes)} schemes with eligibility text")

    print(f"[1/2] retrieval on {args.retrieval} schemes...")
    ret = run_retrieval(schemes, random.Random(SEED), args.retrieval)
    print("  recall@10:", ret["recall_at_10"], " mean pool:", ret["mean_pool"])

    print(f"[2/2] eligibility on ~{args.eligibility} pairs...")
    eli = run_eligibility(schemes, random.Random(SEED + 1), args.eligibility)
    print(f"  SYSTEM false-eligible: {eli['system_false_eligible_rate']}% ({eli['system_false_eligible_count']})")
    print(f"  LLM-alone false-eligible: {eli['false_eligible_rate']}% ({eli['false_eligible_count']})  "
          f"rejected(all): {eli['correctly_rejected_all']}%  rejected(text): {eli['correctly_rejected_text_states_it']}%")
    print("  by kind:", json.dumps(eli["by_kind"]))

    (OUT / "results.json").write_text(json.dumps({"retrieval": ret, "eligibility": eli}, indent=2,
                                                 ensure_ascii=False, default=list), encoding="utf-8")
    write_report(ret, eli)
    print("wrote eval/report.md and eval/results.json")


if __name__ == "__main__":
    main()
