"""Regression tests for the crawler's rate limiter.

Every case here corresponds to a bug that actually cost a crawl run:
a per-worker sleep that multiplied the real request rate, workers burning their
retry budget while the server was asking everyone to stop, and a penalty that
escalated forever because it counted lifetime 429s instead of recent ones.
"""

from __future__ import annotations

import asyncio

import pytest

from app.ingest.client import AdaptiveLimiter


@pytest.mark.asyncio
async def test_pacing_is_global_not_per_worker():
    # Four workers sharing a 50ms interval must produce ~4 sends per 200ms, not
    # 4 sends immediately. This is the bug that got the first crawl 429'd.
    limiter = AdaptiveLimiter(concurrency=4, interval=0.05)
    loop = asyncio.get_running_loop()
    started = loop.time()

    async def send():
        await limiter.acquire()
        limiter.release()

    await asyncio.gather(*(send() for _ in range(8)))
    elapsed = loop.time() - started
    assert elapsed >= 0.05 * 7 * 0.8, f"sends were not paced: {elapsed:.3f}s"


@pytest.mark.asyncio
async def test_penalty_widens_the_interval():
    limiter = AdaptiveLimiter(concurrency=2, interval=0.01)
    before = limiter.interval
    await limiter.penalise(0.01)
    assert limiter.interval > before


@pytest.mark.asyncio
async def test_second_worker_waits_instead_of_returning_immediately():
    """A worker arriving during a cool-down must block until it lifts."""
    limiter = AdaptiveLimiter(concurrency=2, interval=0.001)
    loop = asyncio.get_running_loop()

    first = asyncio.create_task(limiter.penalise(0.15))
    await asyncio.sleep(0.02)  # let the first worker close the gate

    started = loop.time()
    await limiter.penalise(None)
    waited = loop.time() - started

    await first
    assert waited > 0.05, "second worker returned early and would burn its retries"


@pytest.mark.asyncio
async def test_penalty_is_served_once_not_per_worker():
    limiter = AdaptiveLimiter(concurrency=4, interval=0.001)
    await asyncio.gather(*(limiter.penalise(0.05) for _ in range(4)))
    assert limiter.penalties == 1


@pytest.mark.asyncio
async def test_retry_after_header_is_honoured():
    limiter = AdaptiveLimiter(concurrency=1, interval=0.001)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await limiter.penalise(0.2)
    assert loop.time() - started >= 0.18


@pytest.mark.asyncio
async def test_success_decays_recent_pressure():
    # Without decay, one bad minute pinned the crawl at a 30s pause for the rest
    # of the run even after the server had recovered.
    limiter = AdaptiveLimiter(concurrency=1, interval=0.001)
    await limiter.penalise(0.01)
    await limiter.penalise(0.01)
    assert limiter._recent_penalties == 2
    for _ in range(100):
        limiter.reward()
    assert limiter._recent_penalties < 2


@pytest.mark.asyncio
async def test_interval_decays_back_towards_base_after_a_clean_run():
    limiter = AdaptiveLimiter(concurrency=1, interval=0.01)
    await limiter.penalise(0.01)
    widened = limiter.interval
    for _ in range(500):
        limiter.reward()
    assert limiter.interval < widened
    assert limiter.interval >= 0.01


@pytest.mark.asyncio
async def test_interval_is_capped():
    limiter = AdaptiveLimiter(concurrency=1, interval=0.5, max_interval=1.0)
    for _ in range(10):
        await limiter.penalise(0.001)
    assert limiter.interval <= 1.0
