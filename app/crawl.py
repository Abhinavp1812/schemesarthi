"""Phase 2+3 - fill the database.  Run:

    venv/Scripts/python -m app.crawl              # everything (~30-40 min)
    venv/Scripts/python -m app.crawl --limit 50   # small test: 50 schemes' details
    venv/Scripts/python -m app.crawl --facets     # only redo facets + ages
    venv/Scripts/python -m app.crawl --refresh    # weekly sync: re-check all text (see db.save_detail)

Four passes, each saving its own work, so a crash costs only that pass and a
re-run continues from what is already in the database:

  1. catalogue  every scheme's name/state/ministry       (~50 search requests)
  2. details    full text for each scheme                 (~4,800 requests)
  3. facets     "which schemes match gender=Female?" etc.  (~170 values)
  4. ages       "which schemes accept a 25-year-old?"      (21 ages + disability %)
"""

import argparse
import asyncio
import sys
import time

from app import clean, db
from app.facets import AGE_GRID, BINARY_FACETS, ELIGIBILITY_FACETS, METADATA_FACETS, age_window
from app.myscheme import MyScheme

RANGE_FACETS = {"age-general", "disabilityPercentage"}   # handled in pass 4


def progress(label: str, done: int, total: int, started: float) -> None:
    rate = done / max(time.monotonic() - started, 1e-6)
    eta = (total - done) / rate if rate else 0
    sys.stdout.write(f"\r  {label}: {done}/{total}  {rate:4.1f}/s  eta {eta:4.0f}s   ")
    sys.stdout.flush()
    if done >= total:
        print()


async def pass_catalogue(api: MyScheme, retire: bool = True) -> int:
    print("[1/4] catalogue")
    hits = await api.search_all()
    rows = {}
    for hit in hits:
        s = clean.summary_from_hit(hit)
        if s:
            rows.setdefault(s["slug"], s)   # the portal sometimes lists a slug twice
    with db.session() as conn:
        for s in rows.values():
            db.upsert_summary(conn, s)
        # A sanity floor before retiring anything: a half-failed catalogue
        # fetch must not hide 4,000 schemes from every user.
        retired = db.mark_retired(conn, set(rows)) if retire and len(rows) > 3000 else 0
    print(f"  {len(rows)} schemes listed, {retired} newly retired")
    return len(rows)


async def pass_details(api: MyScheme, limit: int | None, refresh: bool = False) -> None:
    with db.session() as conn:
        todo = db.slugs_needing_detail(conn, refresh)
    if limit:
        todo = todo[:limit]
    print(f"[2/4] details: {len(todo)} to fetch{' (refresh: re-checking all)' if refresh else ''}")
    started, done, missing, failed = time.monotonic(), 0, 0, 0
    outcomes = {"added": 0, "updated": 0, "unchanged": 0}

    async def fetch(slug: str):
        nonlocal done, missing, failed
        try:
            data = await api.detail(slug)
            with db.session() as conn:
                if data:
                    outcomes[db.save_detail(conn, slug, clean.detail_fields(data))] += 1
                else:
                    db.mark_no_detail(conn, slug)
                    missing += 1
        except Exception as exc:          # one bad scheme must not stop 4,800
            failed += 1
            if failed <= 5:
                print(f"\n  detail failed for {slug}: {exc}")
        finally:
            done += 1
            if done % 20 == 0 or done == len(todo):
                progress("details", done, len(todo), started)

    # Batches of 200: progress is saved continuously, and a Ctrl+C loses little.
    for i in range(0, len(todo), 200):
        await asyncio.gather(*(fetch(s) for s in todo[i:i + 200]))
    print(f"  {outcomes}  no detail upstream: {missing}, failed: {failed} (re-run to retry)")
    if outcomes["updated"] or outcomes["added"]:
        print("  -> run `python -m app.index` to embed just the new/changed schemes")


async def pass_facets(api: MyScheme) -> None:
    print("[3/4] facet inversion")
    wanted = set(ELIGIBILITY_FACETS) | set(BINARY_FACETS) | set(METADATA_FACETS)
    jobs = []
    for facet in await api.facet_catalog():
        ident = facet.get("identifier")
        if ident not in wanted or ident in RANGE_FACETS:
            continue
        for entry in facet.get("entries") or []:
            value, count = entry.get("label"), entry.get("count", 0)
            if value is None or not count:
                continue
            if ident in BINARY_FACETS and str(value) != "Yes":
                continue                     # the "No" list = everything else
            jobs.append((ident, str(value)))
    print(f"  {len(jobs)} facet values to ask about")

    rows, started, done = [], time.monotonic(), 0

    async def ask(ident: str, value: str):
        nonlocal done
        try:
            slugs = await api.slugs_matching([{"identifier": ident, "value": value}])
            rows.extend((slug, ident, value) for slug in slugs)
        except Exception as exc:
            print(f"\n  facet {ident}={value} failed: {exc}")
        finally:
            done += 1
            progress("facets", done, len(jobs), started)

    await asyncio.gather(*(ask(i, v) for i, v in jobs))
    with db.session() as conn:
        n = db.replace_facets(conn, rows)
    print(f"  {n} facet rows across {len({r[0] for r in rows})} schemes")


async def pass_ages(api: MyScheme) -> None:
    print(f"[4/4] age grid: {len(AGE_GRID)} ages")
    seen: dict[str, list[int]] = {}
    count_at: dict[int, int] = {}

    async def sample(age: int):
        # Range facets need top-level min/max. The {"value": "25"} form is
        # ACCEPTED and silently IGNORED - you get every scheme at every age and
        # a database where nothing has an age limit. Hence the check below.
        slugs = await api.slugs_matching([{"identifier": "age-general", "min": age, "max": age}])
        count_at[age] = len(slugs)
        for slug in slugs:
            seen.setdefault(slug, []).append(age)

    await asyncio.gather(*(sample(a) for a in AGE_GRID))
    if len(set(count_at.values())) <= 1:
        raise RuntimeError(f"every age returned the same schemes {count_at}: the age "
                           "filter is being ignored. Refusing to save meaningless data.")
    print("  schemes open at each age:", dict(sorted(count_at.items())))

    with db.session() as conn:
        conn.execute("UPDATE schemes SET age_min=NULL, age_max=NULL")
        for slug, ages in seen.items():
            lo, hi = age_window(ages)
            conn.execute("UPDATE schemes SET age_min=?, age_max=? WHERE slug=?", (lo, hi, slug))

    # Disability % works the same way. A scheme first appearing at 50% needs
    # somewhere in 41-50%, so we store 40 and let the LLM read the exact number.
    pct_seen: dict[str, list[int]] = {}

    async def sample_pct(pct: int):
        slugs = await api.slugs_matching(
            [{"identifier": "disabilityPercentage", "min": pct, "max": pct}])
        for slug in slugs:
            pct_seen.setdefault(slug, []).append(pct)

    await asyncio.gather(*(sample_pct(p) for p in range(0, 101, 10)))
    with db.session() as conn:
        conn.execute("UPDATE schemes SET disability_pct_min=NULL")
        for slug, pcts in pct_seen.items():
            conn.execute("UPDATE schemes SET disability_pct_min=? WHERE slug=?",
                         (max(0, min(pcts) - 10), slug))
    print(f"  {len(pct_seen)} schemes have a disability-% threshold")


async def run(limit: int | None, facets_only: bool, refresh: bool = False) -> None:
    db.init_db()
    api = MyScheme()
    started = time.monotonic()
    try:
        # Each pass is guarded: if facets fail on a rate limit, the details we
        # already saved are safe. Just run the command again.
        passes = [] if facets_only else [("catalogue", pass_catalogue(api, retire=not limit)),
                                         ("details", pass_details(api, limit, refresh))]
        passes += [("facets", pass_facets(api)), ("ages", pass_ages(api))]
        for name, coro in passes:
            try:
                await coro
            except Exception as exc:
                print(f"\n  !! {name} pass failed: {exc}  -> re-run to resume")
    finally:
        await api.close()
    print(f"\nrequests sent: {api.requests_sent}, slow-downs: {api.pacer.times_braked}, "
          f"time: {time.monotonic() - started:.0f}s")
    with db.session() as conn:
        print("database:", db.counts(conn))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only fetch N schemes' details")
    parser.add_argument("--facets", action="store_true", help="only redo facets + ages")
    parser.add_argument("--refresh", action="store_true",
                        help="weekly sync: re-check every scheme's text; only changed ones get re-embedded")
    args = parser.parse_args()
    asyncio.run(run(args.limit, args.facets, args.refresh))
