"""Talks to the myScheme public API, politely.

Two endpoints:
  GET /search/v6/schemes          faceted search, 100 results per page max
  GET /schemes/v5/public/schemes  one scheme's full text, by slug

The important part is the Pacer. A government API WILL say "429 Too Many
Requests" sometimes. How we react decides whether the crawl finishes:

  * ONE global schedule for all workers. If 3 workers each sleep 0.25s you send
    12 req/s, not 4. So workers take numbered "send slots" from one shared clock.
  * ONE shared brake. When any worker gets a 429, everybody stops, waits
    (Retry-After if the server says how long), and the gap between requests
    widens 1.5x. After a long clean run it slowly shrinks back.
"""

import asyncio
import json
import random

import httpx

from app import config

HEADERS = {
    "x-api-key": config.MYSCHEME_API_KEY,
    "accept": "application/json",
    "origin": "https://www.myscheme.gov.in",
    "referer": "https://www.myscheme.gov.in/",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SchemeSarthi-learning-crawler",
}
TEMPORARY_ERRORS = {408, 425, 500, 502, 503, 504}


class Pacer:
    def __init__(self, workers: int, gap: float):
        self.base_gap = gap
        self.gap = gap
        self.slots = asyncio.Semaphore(workers)   # at most N requests in flight
        self.clock_lock = asyncio.Lock()
        self.next_send = 0.0                      # when the next request may go out
        self.brake = asyncio.Event()              # set = go, cleared = everyone wait
        self.brake.set()
        self.clean_streak = 0
        self.times_braked = 0

    async def wait_turn(self) -> None:
        await self.brake.wait()
        await self.slots.acquire()
        loop = asyncio.get_running_loop()
        async with self.clock_lock:
            my_slot = max(loop.time(), self.next_send)
            self.next_send = my_slot + self.gap
        await asyncio.sleep(max(0.0, my_slot - loop.time()))

    def done(self) -> None:
        self.slots.release()

    async def hit_brake(self, retry_after: float | None) -> None:
        if not self.brake.is_set():       # someone else is already braking: just wait
            await self.brake.wait()
            return
        self.brake.clear()
        self.times_braked += 1
        self.clean_streak = 0
        self.gap = min(self.gap * 1.5, 3.0)
        pause = retry_after or min(3.0 * self.times_braked, 30.0)
        print(f"\n  [429] server asked us to slow down: pausing {pause:.0f}s, "
              f"gap now {self.gap:.2f}s")
        await asyncio.sleep(pause)
        self.brake.set()

    def success(self) -> None:
        self.clean_streak += 1
        if self.clean_streak >= 100 and self.gap > self.base_gap:
            self.gap = max(self.base_gap, self.gap * 0.85)
            self.clean_streak = 0


class MyScheme:
    def __init__(self):
        self.pacer = Pacer(config.CRAWL_WORKERS, config.CRAWL_DELAY_S)
        self.http = httpx.AsyncClient(headers=HEADERS, timeout=30, follow_redirects=True)
        self.requests_sent = 0

    async def close(self):
        await self.http.aclose()

    async def _get(self, url: str, params: dict) -> dict:
        errors = 0
        rate_limits = 0
        while errors < 5 and rate_limits < 12:
            await self.pacer.wait_turn()
            was_429 = False
            retry_after = None
            try:
                r = await self.http.get(url, params=params)
                self.requests_sent += 1
                if r.status_code == 429:
                    was_429 = True
                    raw = r.headers.get("retry-after", "")
                    retry_after = float(raw) if raw.replace(".", "", 1).isdigit() else None
                    rate_limits += 1
                elif r.status_code in TEMPORARY_ERRORS:
                    errors += 1
                else:
                    r.raise_for_status()
                    body = r.json()
                    self.pacer.success()
                    return body
            except (httpx.HTTPError, json.JSONDecodeError):
                errors += 1
            finally:
                self.pacer.done()          # always give the slot back before sleeping

            if was_429:
                await self.pacer.hit_brake(retry_after)   # slow down the WHOLE crawl
            else:
                # exponential backoff + jitter: 1s, 2s, 4s, 8s... plus a random bit
                await asyncio.sleep(min(2 ** errors, 30) + random.uniform(0, 0.5))
        raise RuntimeError(f"giving up on {url} {params}")

    # --- search -------------------------------------------------------------

    async def search_page(self, filters: list | None, start: int, size: int = config.PAGE_SIZE):
        body = await self._get(config.MYSCHEME_SEARCH, {
            "lang": "en",
            "q": json.dumps(filters or []),
            "keyword": "",
            # Sort by NAME, not relevance. Relevance order changes between
            # requests, so paging through it silently skips and repeats rows.
            "sort": "schemename-asc",
            "from": start,
            "size": size,
        })
        return body["data"]

    async def search_all(self, filters: list | None = None) -> list[dict]:
        """Every search hit for a filter, following all pages."""
        first = await self.search_page(filters, 0)
        total = first["hits"]["page"]["total"]
        hits = list(first["hits"]["items"])
        pages = await asyncio.gather(
            *(self.search_page(filters, s) for s in range(config.PAGE_SIZE, total, config.PAGE_SIZE))
        )
        for p in pages:
            hits.extend(p["hits"]["items"])
        return hits

    async def slugs_matching(self, filters: list) -> list[str]:
        return [h["fields"]["slug"] for h in await self.search_all(filters)]

    async def facet_catalog(self) -> list[dict]:
        """The list of facets (and their values) the portal itself offers.
        Read live, so a new state or occupation upstream needs no code change."""
        return (await self.search_page(None, 0, size=1))["facets"]

    # --- detail -------------------------------------------------------------

    async def detail(self, slug: str) -> dict | None:
        body = await self._get(config.MYSCHEME_DETAIL, {"slug": slug, "lang": "en"})
        return body.get("data")   # None = portal lists it but has no detail document
