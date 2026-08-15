"""Async client for the myScheme public API.

Two endpoints matter:
  GET /search/v6/schemes            - faceted search, max page size 100
  GET /schemes/v5/public/schemes    - one scheme's full text, keyed by slug

Everything here is read-only and rate-limited. Failures are retried with
exponential backoff plus jitter, because a free public API that occasionally
429s is the normal case, not the exceptional one - handling that gracefully is
the difference between a script and an ingest pipeline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import Any

import httpx

from app.config import (
    CRAWL_CONCURRENCY,
    CRAWL_DELAY_S,
    CRAWL_PAGE_SIZE,
    MYSCHEME_API_KEY,
    MYSCHEME_DETAIL,
    MYSCHEME_SEARCH,
)

log = logging.getLogger(__name__)

HEADERS = {
    "x-api-key": MYSCHEME_API_KEY,
    "accept": "application/json",
    "origin": "https://www.myscheme.gov.in",
    "referer": "https://www.myscheme.gov.in/",
    "user-agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"
    ),
}

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class MySchemeError(RuntimeError):
    pass


class RateLimited(MySchemeError):
    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("HTTP 429")
        self.retry_after = retry_after


class AdaptiveLimiter:
    """A global pacer that learns the server's tolerance.

    The first version of this crawler used a plain semaphore and a fixed sleep.
    It burst to ~30 req/s and the portal 429'd 3,062 of 4,749 detail fetches.

    Two things were wrong. Pacing was per-worker, so N workers each sleeping
    `delay` still produced N times the intended rate; and every worker reacted
    to its own 429 independently, so a server asking us to slow down got hit by
    all the other workers regardless.

    This fixes both. Pacing is a single global schedule of send slots, and a 429
    closes one gate that every worker waits on - so the whole crawl backs off
    together, honouring `Retry-After` when the server sends it, and the interval
    widens multiplicatively and then decays back down as requests succeed.
    """

    def __init__(self, concurrency: int, interval: float, max_interval: float = 3.0) -> None:
        self._sem = asyncio.Semaphore(concurrency)
        self._interval = interval
        self._base_interval = interval
        self._max_interval = max_interval
        self._lock = asyncio.Lock()
        self._next_slot = 0.0
        self._gate = asyncio.Event()
        self._gate.set()
        self._ok_streak = 0
        self._recent_penalties = 0
        self.penalties = 0

    async def acquire(self) -> None:
        await self._gate.wait()
        await self._sem.acquire()
        loop = asyncio.get_running_loop()
        async with self._lock:
            now = loop.time()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        delay = slot - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)

    def release(self) -> None:
        self._sem.release()

    async def penalise(self, retry_after: float | None) -> None:
        """Widen the interval and pause every worker for a cool-down.

        Only the first worker to arrive serves the penalty; the rest wait on the
        gate. They must *wait* rather than return early - an earlier version let
        them return immediately, so they burned their whole retry budget in
        milliseconds while the server was still asking everyone to stop.
        """
        if not self._gate.is_set():
            await self._gate.wait()
            return
        self._gate.clear()
        self.penalties += 1
        self._recent_penalties += 1
        self._ok_streak = 0
        self._interval = min(self._interval * 1.5, self._max_interval)
        # Escalation is driven by *recent* pressure, which decays, not by a
        # lifetime counter. A cumulative counter meant one bad minute pinned the
        # crawl at a 60s pause for the rest of the run even after the server had
        # long recovered.
        pause = retry_after if retry_after else min(3.0 * self._recent_penalties, 30.0)
        log.warning("rate limited; pausing %.1fs, interval now %.3fs (recent=%d)",
                    pause, self._interval, self._recent_penalties)
        try:
            await asyncio.sleep(pause)
        finally:
            self._gate.set()

    def reward(self) -> None:
        """Ease back towards the base rate after a clean run."""
        self._ok_streak += 1
        if self._ok_streak % 50 == 0 and self._recent_penalties > 0:
            self._recent_penalties -= 1
        if self._ok_streak >= 100 and self._interval > self._base_interval:
            self._interval = max(self._base_interval, self._interval * 0.85)
            self._ok_streak = 0

    @property
    def interval(self) -> float:
        return self._interval


class MySchemeClient:
    def __init__(
        self,
        concurrency: int = CRAWL_CONCURRENCY,
        delay: float = CRAWL_DELAY_S,
        max_retries: int = 5,
        max_rate_limit_retries: int = 12,
        timeout: float = 30.0,
    ) -> None:
        self._limiter = AdaptiveLimiter(concurrency, delay)
        self._max_retries = max_retries
        self._max_rate_limit_retries = max_rate_limit_retries
        self._client = httpx.AsyncClient(
            headers=HEADERS,
            timeout=timeout,
            limits=httpx.Limits(max_connections=concurrency * 2),
            follow_redirects=True,
        )
        self.request_count = 0

    async def __aenter__(self) -> MySchemeClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._client.aclose()

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        raw = response.headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            return None

    async def _get(self, url: str, params: dict) -> dict:
        last_error: Exception | None = None
        attempt = 0
        rate_limit_hits = 0
        # A 429 is the server pacing us, not our request being wrong, so it gets
        # its own generous budget. Counting it against `max_retries` meant a
        # busy minute permanently failed requests that would have succeeded
        # seconds later.
        while attempt < self._max_retries and rate_limit_hits < self._max_rate_limit_retries:
            await self._limiter.acquire()
            penalty: float | None = None
            rate_limited = False
            try:
                response = await self._client.get(url, params=params)
                self.request_count += 1
                if response.status_code == 429:
                    raise RateLimited(self._retry_after(response))
                if response.status_code in RETRYABLE_STATUS:
                    raise MySchemeError(f"HTTP {response.status_code}")
                response.raise_for_status()
                payload = response.json()
                if payload.get("statusCode") not in (200, None):
                    raise MySchemeError(
                        f"API said {payload.get('statusCode')}: "
                        f"{payload.get('errorDescription')}"
                    )
                self._limiter.reward()
                return payload
            except RateLimited as exc:
                last_error = exc
                rate_limited = True
                penalty = exc.retry_after
            except (httpx.HTTPError, MySchemeError, json.JSONDecodeError) as exc:
                last_error = exc
            finally:
                # Always give the slot back before sleeping, so a coroutine
                # serving a penalty is not also holding capacity hostage.
                self._limiter.release()

            if rate_limited:
                rate_limit_hits += 1
                # Slow the entire crawl, not just this coroutine.
                await self._limiter.penalise(penalty)
                continue

            sleep_for = min(2 ** attempt, 30) + random.uniform(0, 0.5)
            attempt += 1
            log.debug("retry %s/%s after %s (%.1fs)", attempt, self._max_retries,
                      last_error, sleep_for)
            await asyncio.sleep(sleep_for)
        raise MySchemeError(f"giving up on {url} params={params}: {last_error}")

    @property
    def rate_penalties(self) -> int:
        return self._limiter.penalties

    # -- search ------------------------------------------------------------

    async def search(
        self,
        filters: list[dict] | None = None,
        keyword: str = "",
        frm: int = 0,
        size: int = CRAWL_PAGE_SIZE,
        sort: str = "schemename-asc",
    ) -> dict:
        payload = await self._get(
            MYSCHEME_SEARCH,
            {
                "lang": "en",
                "q": json.dumps(filters or []),
                "keyword": keyword,
                "sort": sort,
                "from": frm,
                "size": size,
            },
        )
        return payload["data"]

    async def search_all_slugs(
        self, filters: list[dict] | None = None, keyword: str = ""
    ) -> list[str]:
        """Every slug matching a filter, following pagination to the end.

        Sorted by scheme name rather than relevance: relevance ordering is not
        stable across requests, which silently duplicates and drops rows once
        you page past the first screen.
        """
        first = await self.search(filters, keyword, frm=0, size=CRAWL_PAGE_SIZE)
        total = first["hits"]["page"]["total"]
        slugs = [it["fields"]["slug"] for it in first["hits"]["items"]]

        offsets = list(range(CRAWL_PAGE_SIZE, total, CRAWL_PAGE_SIZE))
        if offsets:
            pages = await asyncio.gather(
                *(self.search(filters, keyword, frm=o, size=CRAWL_PAGE_SIZE) for o in offsets),
                return_exceptions=True,
            )
            for page in pages:
                if isinstance(page, BaseException):
                    log.warning("page failed for filters=%s: %s", filters, page)
                    continue
                slugs.extend(it["fields"]["slug"] for it in page["hits"]["items"])
        return slugs

    async def search_all_items(self, keyword: str = "") -> list[dict]:
        """Full search rows (not just slugs) for the whole catalogue."""
        first = await self.search(None, keyword, frm=0, size=CRAWL_PAGE_SIZE)
        total = first["hits"]["page"]["total"]
        items = list(first["hits"]["items"])
        offsets = list(range(CRAWL_PAGE_SIZE, total, CRAWL_PAGE_SIZE))
        pages = await asyncio.gather(
            *(self.search(None, keyword, frm=o, size=CRAWL_PAGE_SIZE) for o in offsets),
            return_exceptions=True,
        )
        for page in pages:
            if isinstance(page, BaseException):
                log.warning("catalogue page failed: %s", page)
                continue
            items.extend(page["hits"]["items"])
        return items

    async def facet_catalog(self) -> list[dict]:
        """The facet definitions the portal itself advertises.

        Read live rather than hardcoded, so a new state or occupation appearing
        upstream is picked up by the next sync with no code change.
        """
        data = await self.search(None, "", frm=0, size=1)
        return data["facets"]

    # -- detail ------------------------------------------------------------

    async def detail(self, slug: str) -> dict:
        payload = await self._get(MYSCHEME_DETAIL, {"slug": slug, "lang": "en"})
        return payload["data"]
