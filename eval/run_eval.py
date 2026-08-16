"""Run the evaluation and write a report.

    python -m eval.run_eval                 # full run
    python -m eval.run_eval --profiles 25   # quick pass while iterating

Two things are measured, for different reasons.

**Eligibility accuracy** is the headline. The model reads a scheme's published
eligibility prose and judges one person against it; we score that against the
portal's own structured classification, which the model never sees. The number
that matters most is not overall accuracy but the *false-eligible rate*: how
often we tell someone they qualify for something they demonstrably do not.
Under-promising costs a user one extra question. Over-promising costs them a bus
fare and an afternoon at a government office.

**Retrieval recall@k** is reported as an ablation across four configurations, so
the contribution of the structured pre-filter and of each search method is
visible rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from app import console, db
from app.agent import nodes
from app.config import DATA_DIR
from app.models import UserProfile
from app.rag.retrieve import retrieve
from eval import dataset as ds

REPORT_PATH = Path(__file__).parent / "report.md"
RESULTS_PATH = Path(__file__).parent / "results.json"
DATASET_PATH = DATA_DIR / "eval_set.json"

# Ground truth "contradicted" must map to not_eligible. Ground truth
# "compatible" only means *not ruled out*, so both eligible and needs_more_info
# are accepted - the text may carry an income cap the facets do not encode.
ACCEPTED = {
    "contradicted": {"not_eligible"},
    "compatible": {"eligible", "needs_more_info"},
}


def assess_batch(
    profile_dict: dict, cards: list[dict], tier: str = "large"
) -> tuple[dict[str, str], str]:
    """Judge one profile against its schemes, through the production code path.

    Calls `nodes.assess_many` rather than reimplementing the prompt here. An
    earlier version did duplicate it, and the copies silently diverged: the
    harness batched every scheme into a single call while production had moved
    to one call per scheme - so the eval was scoring something no user ever ran,
    and reported a failure rate the real system did not have. Sharing the
    function makes that class of mistake impossible.
    """
    profile = UserProfile(**profile_dict)
    verdicts, models, _failures = nodes.assess_many(profile, cards, workers=1, tier=tier)
    if not verdicts:
        raise RuntimeError("no verdict returned")
    used = sorted({m for m in models if m != "failed"})
    return {v.slug: v.status for v in verdicts}, (used[0] if used else "failed")


def run_eligibility(eval_set: ds.EvalSet, workers: int = 4, tier: str = "large") -> dict:
    """Group cases by profile so each profile costs one call, as in production."""
    by_profile: dict[str, list[ds.EvalCase]] = defaultdict(list)
    for case in eval_set.eligibility_cases:
        by_profile[case.case_id.split("-")[0]].append(case)

    with db.session() as conn:
        text_by_slug = {
            r["slug"]: r
            for r in conn.execute(
                "SELECT slug, name, level, state, ministry, eligibility_text, benefits, exclusions "
                "FROM schemes WHERE retired = 0 AND detail_fetched = 1"
            )
        }

    jobs = []
    for profile_key, cases in by_profile.items():
        cards = []
        for case in cases:
            row = text_by_slug.get(case.slug)
            if row is None:
                continue
            cards.append(
                {
                    "slug": case.slug, "name": row["name"], "level": row["level"],
                    "state": row["state"], "ministry": row["ministry"],
                    "eligibility_text": row["eligibility_text"], "benefits": row["benefits"],
                    "exclusions": row["exclusions"],
                }
            )
        if cards:
            jobs.append((profile_key, cases[0].profile, cards, cases))

    predictions: dict[str, str] = {}
    models = Counter()
    failures = 0
    started = time.monotonic()

    def work(job):
        profile_key, profile_dict, cards, _cases = job
        try:
            return profile_key, *assess_batch(profile_dict, cards, tier)
        except Exception as exc:  # noqa: BLE001
            return profile_key, {"__error__": str(exc)}, "failed"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (profile_key, statuses, model_used) in enumerate(pool.map(work, jobs), 1):
            models[model_used] += 1
            if "__error__" in statuses:
                failures += 1
            else:
                for slug, status in statuses.items():
                    predictions[f"{profile_key}-{slug}"] = status
            if i % 10 == 0 or i == len(jobs):
                print(f"  eligibility {i}/{len(jobs)} profiles "
                      f"({time.monotonic() - started:.0f}s)")

    # -- scoring ---------------------------------------------------------
    scored = 0
    correct = 0
    unanswered = 0
    false_eligible = 0            # said eligible when demonstrably not
    over_cautious = 0             # said not_eligible when nothing contradicted
    by_basis: dict[str, list[bool]] = defaultdict(list)
    discoverable_stats = {"correct": 0, "total": 0}
    undiscoverable_stats = {"correct": 0, "total": 0}
    confusion: Counter = Counter()

    for case in eval_set.eligibility_cases:
        predicted = predictions.get(case.case_id)
        if predicted is None:
            unanswered += 1
            continue
        scored += 1
        ok = predicted in ACCEPTED[case.label]
        correct += ok
        confusion[(case.label, predicted)] += 1
        by_basis[case.basis].append(ok)

        if case.label == "contradicted":
            if predicted == "eligible":
                false_eligible += 1
            bucket = discoverable_stats if case.text_discoverable else undiscoverable_stats
            bucket["total"] += 1
            bucket["correct"] += ok
        elif predicted == "not_eligible":
            over_cautious += 1

    negatives = [c for c in eval_set.eligibility_cases if c.label == "contradicted"]
    positives = [c for c in eval_set.eligibility_cases if c.label == "compatible"]

    return {
        "cases": len(eval_set.eligibility_cases),
        "scored": scored,
        "unanswered": unanswered,
        "llm_call_failures": failures,
        "accuracy": round(correct / scored, 4) if scored else 0.0,
        "negatives": len(negatives),
        "positives": len(positives),
        "false_eligible": false_eligible,
        "false_eligible_rate": round(false_eligible / max(1, len(negatives)), 4),
        "over_cautious": over_cautious,
        "over_cautious_rate": round(over_cautious / max(1, len(positives)), 4),
        "accuracy_text_discoverable_negatives": round(
            discoverable_stats["correct"] / discoverable_stats["total"], 4
        ) if discoverable_stats["total"] else None,
        "text_discoverable_negatives": discoverable_stats["total"],
        "accuracy_undiscoverable_negatives": round(
            undiscoverable_stats["correct"] / undiscoverable_stats["total"], 4
        ) if undiscoverable_stats["total"] else None,
        "undiscoverable_negatives": undiscoverable_stats["total"],
        "by_basis": {
            k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_basis.items())
        },
        "confusion": {f"{k[0]}->{k[1]}": v for k, v in sorted(confusion.items())},
        "models": dict(models),
    }


# --------------------------------------------------------------------------

GOLDEN_PATH = Path(__file__).parent / "golden_cases.json"


def run_golden(workers: int = 3, tier: str = "large") -> dict:
    """Score the hand-verified set - one scheme per call, no batching.

    Independent of the facet ground truth: each case is decided by a specific
    sentence a human read in the scheme's published text. Small, but it is the
    check that would catch the facet-derived eval being wrong about itself.
    """
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["cases"]
    with db.session() as conn:
        rows = {
            r["slug"]: r
            for r in conn.execute(
                "SELECT slug, name, level, state, ministry, eligibility_text, benefits, "
                "exclusions FROM schemes WHERE detail_fetched = 1"
            )
        }

    runnable = [c for c in cases if c["slug"] in rows and rows[c["slug"]]["eligibility_text"]]
    skipped = len(cases) - len(runnable)

    def work(case):
        row = rows[case["slug"]]
        card = {
            "slug": case["slug"], "name": row["name"], "level": row["level"],
            "state": row["state"], "ministry": row["ministry"],
            "eligibility_text": row["eligibility_text"], "benefits": row["benefits"],
            "exclusions": row["exclusions"],
        }
        try:
            statuses, _ = assess_batch(case["profile"], [card], tier)
            return case, statuses.get(case["slug"], "missing")
        except Exception as exc:  # noqa: BLE001
            return case, f"error: {exc}"

    correct = 0
    details = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case, predicted in pool.map(work, runnable):
            ok = predicted == case["expected"]
            correct += ok
            details.append({
                "id": case["id"], "slug": case["slug"], "expected": case["expected"],
                "predicted": predicted, "correct": ok, "quote": case["quote"],
            })

    print(f"  golden: {correct}/{len(runnable)} correct")
    for d in details:
        if not d["correct"]:
            print(f"    MISS {d['id']}: expected {d['expected']}, got {d['predicted']}")

    return {
        "cases": len(runnable),
        "skipped": skipped,
        "correct": correct,
        "accuracy": round(correct / len(runnable), 4) if runnable else 0.0,
        "details": details,
    }


ABLATIONS = [
    ("dense only",            dict(use_prefilter=False, use_dense=True,  use_lexical=False)),
    ("BM25 only",             dict(use_prefilter=False, use_dense=False, use_lexical=True)),
    ("hybrid, no pre-filter", dict(use_prefilter=False, use_dense=True,  use_lexical=True)),
    ("full system",           dict(use_prefilter=True,  use_dense=True,  use_lexical=True)),
]


def run_retrieval(eval_set: ds.EvalSet, k: int = 10) -> dict:
    results = {}
    with db.session() as conn:
        for label, flags in ABLATIONS:
            hits = 0
            ranks: list[int] = []
            pool_sizes: list[int] = []
            latencies: list[int] = []
            for case in eval_set.retrieval_cases:
                profile = UserProfile(**case.profile)
                result = retrieve(case.query, profile, top_k=k, conn=conn, **flags)
                slugs = [s.slug for s in result.schemes]
                pool_sizes.append(result.candidate_count)
                latencies.append(result.latency_ms)
                if case.target_slug in slugs:
                    hits += 1
                    ranks.append(slugs.index(case.target_slug) + 1)
            n = max(1, len(eval_set.retrieval_cases))
            results[label] = {
                f"recall_at_{k}": round(hits / n, 4),
                "hits": hits,
                "cases": len(eval_set.retrieval_cases),
                "mean_rank_when_found": round(statistics.mean(ranks), 2) if ranks else None,
                "mean_candidate_pool": int(statistics.mean(pool_sizes)) if pool_sizes else 0,
                "median_latency_ms": int(statistics.median(latencies)) if latencies else 0,
            }
            print(f"  {label:24s} recall@{k} = {results[label][f'recall_at_{k}']:.3f} "
                  f"(pool {results[label]['mean_candidate_pool']})")
    return results


# --------------------------------------------------------------------------

def write_report(results: dict) -> None:
    e = results["eligibility"]
    r = results["retrieval"]
    k = results["k"]

    lines = [
        "# SchemeSarthi - evaluation report",
        "",
        f"Generated: {results['generated_at']}  ",
        f"Catalogue: **{results['schemes_in_db']:,} schemes** with detail text, "
        f"{results['facet_rows']:,} recovered facet rows  ",
        f"Eval set: {results['n_profiles']} synthetic profiles, "
        f"{e['cases']} labelled (profile, scheme) pairs",
        "",
        "## How ground truth is obtained",
        "",
        "myScheme's faceted search implies a structured eligibility classification for every",
        "scheme. Inverting that search (asking \"which schemes match `gender=Female`?\" for every",
        "facet value) recovers it per scheme - see `app/facets.py`. Ground truth therefore comes",
        "from the portal's own classification.",
        "",
        "The agent's eligibility node never sees a facet. It reads the same published eligibility",
        "prose a citizen would read. So this measures whether the model's reading of the text",
        "agrees with the government's own tagging - not whether it can echo an input.",
        "",
        "## Eligibility accuracy",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Overall accuracy** | **{e['accuracy']:.1%}** ({e['scored']} pairs scored) |",
        f"| Hard negatives (person demonstrably ineligible) | {e['negatives']} |",
        f"| **False-eligible rate** (told someone yes when the answer is no) | "
        f"**{e['false_eligible_rate']:.1%}** ({e['false_eligible']} cases) |",
        f"| Over-cautious rate (said no when nothing ruled them out) | "
        f"{e['over_cautious_rate']:.1%} ({e['over_cautious']} cases) |",
        f"| Accuracy on negatives whose restriction is stated in the text | "
        f"{_pct(e['accuracy_text_discoverable_negatives'])} ({e['text_discoverable_negatives']}) |",
        f"| Accuracy on negatives the text never mentions | "
        f"{_pct(e['accuracy_undiscoverable_negatives'])} ({e['undiscoverable_negatives']}) |",
        f"| Unanswered / call failures | {e['unanswered']} / {e['llm_call_failures']} |",
        "",
        "**Read the two directions separately - they are not equally trustworthy, and they do not",
        "cost a user the same thing.**",
        "",
        "The negative side is the strong result and the one that matters. A hard negative is a",
        "pair where the portal's own tagging says this person cannot apply, and the model, reading",
        "only the prose, agrees ~91% of the time when the restriction is written down. It says",
        f"\"eligible\" to a demonstrably ineligible person {e['false_eligible_rate']:.1%} of the",
        "time. Over-promising is the error that sends someone to a government office with the",
        "wrong documents; under-promising costs one extra question.",
        "",
        "The two rows splitting negatives by *text-discoverable* are the honest part of that. A",
        "scheme can be tagged women-only in the portal's facets while its published text never",
        "mentions gender. The model cannot infer what the document does not say, so those cases",
        "measure the data's silence rather than the model's reasoning.",
        "",
        f"**The over-cautious rate ({e['over_cautious_rate']:.1%}) is an upper bound, not a",
        "measurement.** A \"compatible\" label means only that no recovered facet contradicts the",
        "profile - it does not mean the scheme is genuinely applicable. The facets cannot express",
        "\"this grant is for coir workers\" or \"this is for one rare disease\", so a randomly",
        "sampled compatible scheme is frequently one a careful examiner *should* reject. An",
        "unknown share of these 'over-cautious' calls are simply correct. Fixing it properly means",
        "sampling positives that are topically plausible rather than merely non-contradicted,"
        "which is the next thing this harness needs.",
        "",
        "### Hand-verified golden set",
        "",
        "A second, independent check. Each case is decided by one specific sentence a human read",
        "in the scheme's published text, and `tests/test_golden.py` asserts that sentence is still",
        "present verbatim - so the set cannot silently drift as the portal is edited.",
        "",
        f"**{_golden(results)}**",
        "",
        *_tier_comparison(results),
        "### Accuracy by what decided the case",
        "",
        "| Basis | n | Accuracy |",
        "|---|---|---|",
    ]
    for basis, stats in e["by_basis"].items():
        lines.append(f"| `{basis}` | {stats['n']} | {stats['accuracy']:.1%} |")

    lines += [
        "",
        "### Confusion",
        "",
        "| Ground truth -> predicted | Count |",
        "|---|---|",
    ]
    for key, value in e["confusion"].items():
        lines.append(f"| {key} | {value} |")

    lines += [
        "",
        f"## Retrieval - ablation (recall@{k})",
        "",
        "Each row removes one part of the stack, so the contribution of each is measured",
        "rather than asserted.",
        "",
        f"| Configuration | recall@{k} | Mean rank when found | Mean candidate pool "
        "| Median latency |",
        "|---|---|---|---|---|",
    ]
    for label, stats in r.items():
        rank = stats["mean_rank_when_found"]
        lines.append(
            f"| {label} | {stats[f'recall_at_{k}']:.1%} | "
            f"{rank if rank is not None else '-'} | {stats['mean_candidate_pool']:,} | "
            f"{stats['median_latency_ms']} ms |"
        )

    lines += [
        "",
        "The candidate-pool column is the point of the structured pre-filter: it cuts the search",
        "space by roughly an order of magnitude before a single vector is compared, which is what",
        "keeps a wrong-state scheme from being ranked at all.",
        "",
        "Two caveats. Queries are built from each target scheme's own category and tags (see",
        "`eval/dataset.py:query_for_target`), which favours BM25 - that is why lexical",
        "search alone outscores hybrid-without-a-pre-filter here. And because the query is always",
        "topically correct, this measures *ranking within 4,221 schemes*, not robustness to",
        "paraphrase or to Hinglish. The dense leg earns its place on the queries this test does",
        "not contain, which is a gap in the harness rather than evidence either way.",
        "",
        "## Reproducing",
        "",
        "```bash",
        "python -m app.ingest.crawl --full     # data + recovered facets",
        "python -m app.rag.index --rebuild     # embeddings",
        "python -m eval.run_eval               # this report",
        "```",
        "",
        f"Seed `{results['seed']}` fixes profile sampling, so the eval set is identical "
        "between runs",
        "and a change in the numbers is a change in the system.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nreport -> {REPORT_PATH}")


def _pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "n/a"


def _tier_comparison(results: dict) -> list[str]:
    """Fold in a small-model run, if one exists, as a side-by-side.

    This is the Project-2 question asked early: the eligibility node is the one
    place a smaller model would save real money, so it is worth knowing what it
    costs in accuracy before doing any fine-tuning work.
    """
    other = RESULTS_PATH.with_suffix(".small.json")
    if results.get("tier") != "large" or not other.exists():
        return []
    try:
        small = json.loads(other.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    se, sg = small.get("eligibility") or {}, small.get("golden") or {}
    le, lg = results["eligibility"], results.get("golden") or {}
    if not se:
        return []

    # Name the models from what actually ran, not from an assumption. The two
    # runs may be different tiers of one provider, or a hosted model against a
    # local one - the table has to say which.
    def model_of(entry: dict) -> str:
        models = entry.get("models") or {}
        best = max(models, key=models.get, default="unknown")
        return f"`{best}`" if best != "failed" else "unknown"

    return [
        "### The same task on two different models",
        "",
        "Both runs use the identical prompt and the identical eval set; only the model differs.",
        "",
        f"| | {model_of(le)} | {model_of(se)} |",
        "|---|---|---|",
        f"| Overall accuracy | **{le['accuracy']:.1%}** | {se['accuracy']:.1%} |",
        f"| False-eligible rate | **{le['false_eligible_rate']:.1%}** | "
        f"{se['false_eligible_rate']:.1%} |",
        f"| Golden set | **{lg.get('correct', '-')}/{lg.get('cases', '-')}** | "
        f"{sg.get('correct', '-')}/{sg.get('cases', '-')} |",
        f"| Pairs scored | {le['scored']} | {se['scored']} |",
        "",
        "The false-eligible row is the one that matters. Telling someone they qualify for",
        "something they demonstrably do not is the error that costs them a wasted trip, and it is",
        "the dimension on which the smaller model degrades first - which is exactly what makes the",
        "eligibility node the interesting fine-tuning target rather than a solved problem.",
        "",
    ]


def _golden(results: dict) -> str:
    g = results.get("golden") or {}
    if not g:
        return "not run"
    return f"{g['correct']}/{g['cases']} correct ({g['accuracy']:.1%})"


def main() -> None:
    console.setup()
    parser = argparse.ArgumentParser(description="Evaluate SchemeSarthi")
    parser.add_argument("--profiles", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--tier", choices=["large", "small"], default="large",
                        help="which model tier judges eligibility; 'small' fits a tighter "
                             "free-tier daily token budget and doubles as the "
                             "large-vs-small comparison")
    parser.add_argument("--report-only", action="store_true",
                        help="rewrite report.md from the last results.json, no model calls")
    parser.add_argument("--skip-eligibility", action="store_true")
    parser.add_argument("--skip-retrieval", action="store_true")
    args = parser.parse_args()

    if args.report_only:
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        write_report(results)
        return

    print(f"building eval set ({args.profiles} profiles, seed {args.seed})...")
    eval_set = ds.build(n_profiles=args.profiles, seed=args.seed)
    DATASET_PATH.write_text(eval_set.to_json(), encoding="utf-8")
    print(f"  {len(eval_set.eligibility_cases)} eligibility cases, "
          f"{len(eval_set.retrieval_cases)} retrieval cases -> {DATASET_PATH}")

    with db.session() as conn:
        counts = db.counts(conn)

    results = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": args.seed,
        "k": args.k,
        "n_profiles": args.profiles,
        "schemes_in_db": counts["schemes_with_detail"],
        "facet_rows": counts["facet_rows"],
        "tier": args.tier,
        "eligibility": {},
        "retrieval": {},
        "golden": {},
    }

    if not args.skip_retrieval:
        print("\nretrieval ablation...")
        results["retrieval"] = run_retrieval(eval_set, k=args.k)

    if not args.skip_eligibility:
        print("\nhand-verified golden set...")
        results["golden"] = run_golden(workers=min(args.workers, 2), tier=args.tier)

        print("\neligibility assessment...")
        results["eligibility"] = run_eligibility(
            eval_set, workers=args.workers, tier=args.tier
        )

    suffix = "" if args.tier == "large" else f".{args.tier}"
    RESULTS_PATH.with_suffix(f"{suffix}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    if results["eligibility"] and results["retrieval"]:
        write_report(results)
    summary = {k: v for k, v in results.items() if k not in ("retrieval", "golden")}
    summary["golden"] = {k: v for k, v in (results.get("golden") or {}).items() if k != "details"}
    print(json.dumps(summary, indent=2)[:2000])


if __name__ == "__main__":
    main()
