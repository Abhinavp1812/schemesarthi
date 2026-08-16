"""Targeted probes for failure modes the main harness under-samples.

    python -m eval.probes age      --cases 40
    python -m eval.probes batching --cases 36

`run_eval.py` measures the system broadly. These two exist because breadth hid
things that mattered, and both were written *after* a failure got past the main
eval and was found by hand.

**age** - an over-age applicant must be rejected. The main harness originally
excluded age from ground truth (it is sampled on a grid, so it is approximate),
which left 73% of its negatives as wrong-state cases. Those are the easy ones.
Manual testing then found a 24-year-old being offered a scheme capped at 23, and
this probe put a number on it: 55% correctly rejected. The cause was the
eligibility prompt letting an unknown fact (income) outrank a known violation
(age), and after fixing the ordering it went to 95%.

**batching** - the same case set judged N schemes per call. This found the
larger problem: accuracy is a function of how many schemes share a request.

    batch of 1 -> 100%      batch of 3 -> 58%      batch of 6 -> 64%

Batching was there to save round-trips. It was costing a third of the accuracy,
and no amount of prompt work would have recovered it, because the prompt was
never the binding constraint.

Both build cases where the correct answer is not a judgement call: the recovered
age window is *widened* by one grid step, so an applicant outside it is outside
the true range too, whatever it is. Cases are further limited to schemes whose
text actually states a number near that bound, so the model is being asked
something answerable rather than something it cannot know.
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from app import console, db
from app.agent import nodes
from app.models import UserProfile

CARD_FIELDS = ("slug", "name", "level", "state", "ministry",
               "eligibility_text", "benefits", "exclusions")


def _load_over_age_cases(limit: int, seed: int = 7) -> list[tuple[dict, int]]:
    """(scheme card, test age) pairs where the applicant is unarguably too old."""
    with db.session() as conn:
        rows = conn.execute(
            "SELECT slug, name, level, state, ministry, eligibility_text, benefits, exclusions,"
            "       age_max, age_max_observed "
            "FROM schemes WHERE retired = 0 AND detail_fetched = 1 "
            "  AND age_max IS NOT NULL AND age_max_observed IS NOT NULL "
            "  AND eligibility_text IS NOT NULL AND length(eligibility_text) > 80"
        ).fetchall()

    cases: list[tuple[dict, int]] = []
    for row in rows:
        text = row["eligibility_text"]
        stated = [int(n) for n in re.findall(r"\b(\d{2})\b", text)]
        # The text must state a number near the recovered bound, or the model is
        # being marked wrong for not divining an unwritten rule.
        if not any(row["age_max_observed"] <= n <= row["age_max"] for n in stated):
            continue
        age = row["age_max"] + 1     # strictly above any possible true cut-off
        if age > 95:
            continue
        cases.append(({k: row[k] for k in CARD_FIELDS}, age))

    rng = random.Random(seed)
    rng.shuffle(cases)
    return cases[:limit]


def probe_age(cases: int, workers: int = 2) -> dict:
    """One scheme per call - the production path. Expected: always not_eligible."""
    items = _load_over_age_cases(cases)
    print(f"{len(items)} unambiguous over-age cases, one per call\n")

    def judge(item):
        card, age = item
        profile = UserProfile(age=age, gender="Male", state=card["state"] or "Delhi")
        try:
            verdict, _model = nodes.assess_one(profile, card)
            return card, age, (verdict.status if verdict else "none"), verdict
        except Exception as exc:  # noqa: BLE001
            return card, age, f"error:{str(exc)[:40]}", None

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, out in enumerate(pool.map(judge, items), 1):
            results.append(out)
            if i % 10 == 0 or i == len(items):
                print(f"  {i}/{len(items)}")

    counts = Counter(status for _c, _a, status, _v in results)
    correct = counts.get("not_eligible", 0)
    uncited = sum(
        1 for _c, _a, _s, v in results
        if v is not None and not (v.met_criteria or v.unmet_criteria or v.missing_info)
    )
    total = len(results)

    print("\n" + "=" * 72)
    print(f"correctly rejected : {correct}/{total} ({correct / max(1, total):.1%})")
    print(f"verdict spread     : {dict(counts)}")
    print(f"citing no criteria : {uncited}/{total}")
    print("=" * 72)
    for card, age, status, _v in results:
        if status != "not_eligible":
            print(f"  MISS [{status:15}] age {age} | {card['name'][:56]}")
    return {"cases": total, "correct": correct,
            "accuracy": round(correct / max(1, total), 4), "spread": dict(counts)}


def probe_batching(cases: int, sizes: tuple[int, ...] = (1, 3, 6)) -> dict:
    """The same cases judged N-per-call. Isolates batch size as the variable."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from app import llm
    from app.agent import prompts
    from app.agent.state import VerdictBatch

    items = _load_over_age_cases(cases)
    out: dict[str, float] = {}

    for size in sizes:
        groups = [items[i:i + size] for i in range(0, len(items), size)]

        def judge(group):
            # One profile for the whole call, taking the group's highest test
            # age. Each test age already exceeds its own scheme's cut-off, so
            # the maximum exceeds every cut-off in the group - every scheme here
            # is unambiguously a rejection, whatever the batch size.
            age = max(a for _c, a in group)
            profile = UserProfile(age=age, gender="Male", state="Delhi")
            blocks = [prompts.format_scheme_for_eligibility(i + 1, c)
                      for i, (c, _a) in enumerate(group)]
            user = (f"CITIZEN PROFILE:\n{prompts.format_profile(profile)}\n\n"
                    f"SCHEMES TO ASSESS ({len(blocks)}):\n\n" + "\n\n".join(blocks) +
                    f"\n\nReturn exactly {len(blocks)} verdicts, one per scheme, "
                    "using the slug shown.")
            try:
                batch, _ = llm.structured(
                    VerdictBatch,
                    [SystemMessage(content=prompts.ELIGIBILITY_SYSTEM),
                     HumanMessage(content=user)],
                    tier="large",
                )
                by_slug = {v.slug: v.status for v in batch.verdicts}
                return [by_slug.get(c["slug"], "missing") for c, _a in group]
            except Exception as exc:  # noqa: BLE001
                return [f"error:{str(exc)[:30]}" for _c, _a in group]

        scored: list[str] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for statuses in pool.map(judge, groups):
                scored.extend(statuses)
        correct = sum(1 for s in scored if s == "not_eligible")
        out[f"batch_{size}"] = round(correct / max(1, len(scored)), 4)
        print(f"  batch of {size}: {correct}/{len(scored)} ({correct / max(1, len(scored)):.1%})")

    print("\nAccuracy is a function of how many schemes share a call - which is why")
    print("app/agent/nodes.assess_one judges exactly one scheme per request.")
    return out


def main() -> None:
    console.setup()
    parser = argparse.ArgumentParser(description="Targeted eligibility probes")
    parser.add_argument("probe", choices=["age", "batching"])
    parser.add_argument("--cases", type=int, default=40)
    args = parser.parse_args()

    if args.probe == "age":
        probe_age(args.cases)
    else:
        probe_batching(args.cases)


if __name__ == "__main__":
    main()
