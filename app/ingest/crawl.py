"""The ingest pipeline.

    python -m app.ingest.crawl --full          # everything (~10 min, ~6.5k requests)
    python -m app.ingest.crawl --limit 50      # Stage-2 sized smoke run
    python -m app.ingest.crawl --facets-only   # refresh structured eligibility
    python -m app.ingest.crawl --sync          # weekly cron: only what changed

Four passes:
  1. catalogue - one row per scheme from the search endpoint
  2. details   - the long-form text, one request per scheme
  3. facets    - facet inversion, recovering structured eligibility (app/facets.py)
  4. ages      - the range facet sampled on a grid, bracketed conservatively

Passes 3 and 4 are what make this more than a scraper: they recover the
portal's own eligibility classification without asking an LLM to parse prose.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from datetime import UTC, datetime

from app import console, db
from app.config import DATA_DIR
from app.facets import (
    AGE_GRID,
    BINARY_FACETS,
    ELIGIBILITY_FACETS,
    METADATA_FACETS,
    bracket_age_range,
)
from app.ingest.client import MySchemeClient
from app.ingest.normalize import scheme_from_detail, summary_from_hit
from app.models import SyncReport

log = logging.getLogger("crawl")

RANGE_FACETS = {"age-general", "disabilityPercentage"}


def _progress(label: str, done: int, total: int, started: float) -> None:
    if total <= 0:
        return
    pct = 100 * done / total
    elapsed = time.monotonic() - started
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    sys.stdout.write(f"\r  {label}: {done}/{total} ({pct:5.1f}%) {rate:5.1f}/s eta {eta:5.0f}s   ")
    sys.stdout.flush()
    if done >= total:
        sys.stdout.write("\n")


# --------------------------------------------------------------------------
# Pass 1 - catalogue
# --------------------------------------------------------------------------

async def crawl_catalogue(client: MySchemeClient, limit: int | None = None) -> list[str]:
    print("[1/4] catalogue")
    started = time.monotonic()
    items = await client.search_all_items()
    summaries = [s for s in (summary_from_hit(it) for it in items) if s]
    if limit:
        summaries = summaries[:limit]

    # The portal occasionally lists the same slug under two documents; keep one.
    seen: dict[str, object] = {}
    for s in summaries:
        seen.setdefault(s.slug, s)
    summaries = list(seen.values())

    with db.session() as conn:
        db.upsert_summaries(conn, summaries)
    print(f"  {len(summaries)} schemes catalogued in {time.monotonic() - started:.1f}s")
    return [s.slug for s in summaries]


# --------------------------------------------------------------------------
# Pass 2 - details
# --------------------------------------------------------------------------

DETAIL_CHECKPOINT = 250


async def crawl_details(client: MySchemeClient, slugs: list[str], report: SyncReport) -> None:
    """Fetch full text for each slug, committing every DETAIL_CHECKPOINT schemes.

    Batched rather than one big gather so that an interruption 3,000 schemes in
    costs at most the current batch. Combined with `slugs_missing_detail`, a
    re-run picks up exactly where this left off.
    """
    print(f"[2/4] details for {len(slugs)} schemes")
    if not slugs:
        return
    started = time.monotonic()
    done = 0
    no_detail = 0
    lock = asyncio.Lock()

    async def fetch(slug: str, sink: list) -> None:
        nonlocal done, no_detail
        try:
            data = await client.detail(slug)
            scheme = scheme_from_detail(data)
            if scheme is None:
                # Listed in search, no detail document upstream. Keep the
                # summary row so the scheme stays searchable, and count it.
                async with lock:
                    no_detail += 1
                return
            async with lock:
                sink.append(scheme)
        except Exception as exc:  # noqa: BLE001 - one bad scheme must not stop the crawl
            async with lock:
                report.failed += 1
                if len(report.notes) < 25:
                    report.notes.append(f"detail failed for {slug}: {exc}")
        finally:
            async with lock:
                done += 1
                if done % 25 == 0 or done == len(slugs):
                    _progress("details", done, len(slugs), started)

    for start in range(0, len(slugs), DETAIL_CHECKPOINT):
        batch = slugs[start:start + DETAIL_CHECKPOINT]
        sink: list = []
        await asyncio.gather(*(fetch(s, sink) for s in batch))
        with db.session() as conn:
            for scheme in sink:
                outcome = db.upsert_detail(conn, scheme)
                setattr(report, outcome, getattr(report, outcome) + 1)

    if no_detail:
        report.notes.append(
            f"{no_detail} schemes listed in search have no detail document upstream"
        )
    print(f"  added={report.added} updated={report.updated} unchanged={report.unchanged} "
          f"no_detail={no_detail} failed={report.failed}")


# --------------------------------------------------------------------------
# Pass 3 - facet inversion
# --------------------------------------------------------------------------

async def crawl_facets(client: MySchemeClient) -> int:
    """For every facet value, ask 'which schemes match?' and store the answer."""
    print("[3/4] facet inversion")
    catalog = await client.facet_catalog()
    wanted = set(ELIGIBILITY_FACETS) | set(BINARY_FACETS) | set(METADATA_FACETS)

    jobs: list[tuple[str, str]] = []
    for facet in catalog:
        identifier = facet.get("identifier")
        if identifier not in wanted or identifier in RANGE_FACETS:
            continue
        for entry in facet.get("entries") or []:
            value = entry.get("label")
            count = entry.get("count", 0)
            if value is None or count == 0:
                continue
            # A binary facet's "No" set is the exact complement of its "Yes"
            # set, so crawling it would double the work for zero information.
            if identifier in BINARY_FACETS and str(value) != "Yes":
                continue
            jobs.append((identifier, str(value)))

    print(f"  {len(jobs)} facet values to enumerate")
    started = time.monotonic()
    rows: list[tuple[str, str, str]] = []
    done = 0
    lock = asyncio.Lock()

    async def enumerate_value(identifier: str, value: str) -> None:
        nonlocal done
        try:
            slugs = await client.search_all_slugs([{"identifier": identifier, "value": value}])
            async with lock:
                rows.extend((slug, identifier, value) for slug in slugs)
        except Exception as exc:  # noqa: BLE001
            log.warning("facet %s=%s failed: %s", identifier, value, exc)
        finally:
            async with lock:
                done += 1
                _progress("facets", done, len(jobs), started)

    await asyncio.gather(*(enumerate_value(i, v) for i, v in jobs))

    with db.session() as conn:
        written = db.replace_facets(conn, rows)
    print(f"  {written} facet rows across {len(set(r[0] for r in rows))} schemes")
    return written


# --------------------------------------------------------------------------
# Pass 4 - age and disability ranges
# --------------------------------------------------------------------------

async def crawl_ages(client: MySchemeClient) -> None:
    """Sample the age range facet on a grid, then bracket each scheme's window."""
    print(f"[4/4] age grid ({len(AGE_GRID)} sample points)")
    started = time.monotonic()
    observed: dict[str, list[int]] = {}
    done = 0
    lock = asyncio.Lock()

    per_age_counts: dict[int, int] = {}

    async def sample(age: int) -> None:
        nonlocal done
        try:
            # Range facets take top-level `min`/`max`, NOT `value`. The `value`
            # form is accepted and then silently ignored - it returns the same
            # 4,226 schemes for every age, which looks like a working crawl and
            # produces a table where nothing has an age restriction. Hence the
            # sanity check below.
            slugs = await client.search_all_slugs(
                [{"identifier": "age-general", "min": age, "max": age}]
            )
            async with lock:
                per_age_counts[age] = len(slugs)
                for slug in slugs:
                    observed.setdefault(slug, []).append(age)
        except Exception as exc:  # noqa: BLE001
            log.warning("age %s failed: %s", age, exc)
        finally:
            async with lock:
                done += 1
                _progress("ages", done, len(AGE_GRID), started)

    await asyncio.gather(*(sample(a) for a in AGE_GRID))

    if len(set(per_age_counts.values())) <= 1:
        raise RuntimeError(
            "age facet returned an identical result set for every sampled age "
            f"({per_age_counts}); the filter is being ignored upstream, so the "
            "age data would be meaningless. Refusing to write it."
        )
    print(f"  age sample sizes: {dict(sorted(per_age_counts.items()))}")

    constrained = 0
    with db.session() as conn:
        # Clear first: a scheme that dropped out of every age sample this run
        # must not keep last run's window.
        conn.execute("UPDATE schemes SET age_min=NULL, age_max=NULL, "
                     "age_min_observed=NULL, age_max_observed=NULL")
        db.replace_ages(conn, [(slug, age) for slug, ages in observed.items() for age in ages])
        for slug, ages in observed.items():
            age_min, age_max = bracket_age_range(ages)
            if age_min is not None or age_max is not None:
                constrained += 1
            db.set_age_window(conn, slug, age_min, age_max, min(ages), max(ages))
    print(f"  {len(observed)} schemes sampled, {constrained} have a detectable age restriction")

    # Disability percentage uses the same range mechanism; a scheme's minimum
    # requirement is the lowest sampled percentage at which it still appears.
    print("  disability percentage thresholds")
    pct_grid = list(range(0, 101, 10))
    pct_observed: dict[str, list[int]] = {}

    async def sample_pct(pct: int) -> None:
        try:
            slugs = await client.search_all_slugs(
                [{"identifier": "disabilityPercentage", "min": pct, "max": pct}]
            )
            async with lock:
                for slug in slugs:
                    pct_observed.setdefault(slug, []).append(pct)
        except Exception as exc:  # noqa: BLE001
            log.warning("disability pct %s failed: %s", pct, exc)

    await asyncio.gather(*(sample_pct(p) for p in pct_grid))

    with db.session() as conn:
        for slug, pcts in pct_observed.items():
            # Same conservative widening as ages: a scheme requiring 45% first
            # shows up at the 50% sample, so we record 40% and let the LLM read
            # the exact threshold out of the eligibility text.
            db.set_disability_min(conn, slug, max(0, min(pcts) - 10))
    print(f"  {len(pct_observed)} schemes carry a disability threshold")


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

async def run(
    limit: int | None = None,
    facets_only: bool = False,
    ages_only: bool = False,
    details_only: bool = False,
    refresh: bool = False,
) -> SyncReport:
    db.init_db()
    report = SyncReport(started_at=datetime.now(UTC))
    wall = time.monotonic()

    async def guarded(label: str, coro) -> None:
        """Run one pass; a failure costs that pass, never the whole crawl.

        Each pass commits its own work, so losing the facet pass to a rate limit
        must not throw away an hour of successfully fetched detail text. Re-run
        the command and it resumes from what is already in the database.
        """
        try:
            await coro
        except Exception as exc:  # noqa: BLE001
            report.notes.append(f"{label} pass failed: {exc}")
            print(f"\n  !! {label} pass failed: {exc}\n     re-run to resume", file=sys.stderr)

    async with MySchemeClient() as client:
        if ages_only:
            await guarded("ages", crawl_ages(client))
        elif facets_only:
            await guarded("facets", crawl_facets(client))
            await guarded("ages", crawl_ages(client))
        else:
            if details_only and not refresh:
                # Resume purely from what the database already knows. The
                # catalogue pass hammers the search endpoint, which is rate
                # limited far more tightly than the detail endpoint - there is
                # no reason to spend that budget just to re-learn slugs we
                # already have on disk.
                with db.session() as conn:
                    live_slugs = [r["slug"] for r in
                                  conn.execute("SELECT slug FROM schemes WHERE retired = 0")]
                print(f"[1/4] catalogue skipped; {len(live_slugs)} slugs already in DB")
            else:
                live_slugs = await crawl_catalogue(client, limit=limit)
            report.total_seen = len(live_slugs)

            if refresh:
                todo = live_slugs
            else:
                with db.session() as conn:
                    pending = set(db.slugs_missing_detail(conn))
                todo = [s for s in live_slugs if s in pending]
                skipped = len(live_slugs) - len(todo)
                if skipped:
                    print(f"  resuming: {skipped} schemes already have detail text")
                    report.unchanged += skipped

            await guarded("details", crawl_details(client, todo, report))

            if not details_only:
                await guarded("facets", crawl_facets(client))
                await guarded("ages", crawl_ages(client))

            if not limit:
                # Only trust retirement when we crawled the whole catalogue.
                with db.session() as conn:
                    report.retired = db.mark_retired(conn, set(live_slugs))

        print(f"\nHTTP requests issued: {client.request_count} "
              f"(rate-limit backoffs: {client.rate_penalties})")

    report.finished_at = datetime.now(UTC)
    report.notes.insert(0, f"wall clock {time.monotonic() - wall:.1f}s")
    with db.session() as conn:
        db.record_sync(conn, report)
        print("counts:", db.counts(conn))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl myScheme into SQLite")
    parser.add_argument("--full", action="store_true", help="crawl everything")
    parser.add_argument("--limit", type=int, default=None, help="stop after N schemes")
    parser.add_argument("--facets-only", action="store_true")
    parser.add_argument("--ages-only", action="store_true",
                        help="re-sample only the age/disability range facets")
    parser.add_argument("--details-only", action="store_true")
    parser.add_argument("--refresh", action="store_true",
                        help="re-fetch detail text we already have")
    parser.add_argument("--sync", action="store_true",
                        help="weekly mode: full crawl, change-detected")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    console.setup()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    print(f"data dir: {DATA_DIR}")

    report = asyncio.run(
        run(
            limit=args.limit,
            facets_only=args.facets_only,
            ages_only=args.ages_only,
            details_only=args.details_only,
            refresh=args.refresh or args.sync,
        )
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
