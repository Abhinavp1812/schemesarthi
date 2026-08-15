"""Provider-layer tests. No network: every failure mode is simulated.

The salvage and retry-hint paths exist because of specific errors seen in a real
run against Groq's free tier, and the payloads below are copied from those.
"""

from __future__ import annotations

import pytest

from app import config, llm
from app.agent.state import ProfileExtraction

# Verbatim from a failed run: the 8B model produced correct JSON, and Groq's own
# tool-call parser rejected it with a 400.
TOOL_USE_FAILED = (
    "Error code: 400 - {'error': {'message': \"Failed to call a function. Please adjust your "
    "prompt.\", 'type': 'invalid_request_error', 'code': 'tool_use_failed', "
    "'failed_generation': '<function=ProfileExtraction> {\"age\": null, \"gender\": null, "
    "\"intent\": \"find_schemes\", \"need\": \"agricultural loan subsidy\", "
    "\"occupation\": \"Farmer\", \"search_query_en\": \"agricultural loan subsidy farmer "
    "Maharashtra\", \"state\": \"Maharashtra\"}'}}"
)

RATE_LIMITED = (
    "Error code: 429 - {'error': {'message': 'Rate limit reached for model "
    "`llama-3.1-8b-instant` ... on tokens per minute (TPM): Limit 6000, Used 4117, "
    "Requested 2548. Please try again in 6.65s.', 'code': 'rate_limit_exceeded'}}"
)


class TestSalvage:
    def test_recovers_the_object_groq_rejected(self):
        recovered = llm._salvage_structured(ProfileExtraction, Exception(TOOL_USE_FAILED))
        assert recovered is not None
        assert recovered.state == "Maharashtra"
        assert recovered.occupation == "Farmer"
        assert recovered.intent == "find_schemes"

    def test_brace_matching_stops_at_the_payload_not_the_envelope(self):
        # The payload is nested inside a repr of the error dict, so a greedy
        # `{.*}` would swallow the envelope's closing braces and fail to parse.
        recovered = llm._salvage_structured(ProfileExtraction, Exception(TOOL_USE_FAILED))
        assert recovered.search_query_en.endswith("Maharashtra")

    def test_ignores_unrelated_errors(self):
        assert llm._salvage_structured(ProfileExtraction, Exception("connection reset")) is None

    def test_rejects_a_payload_that_does_not_validate(self):
        # Salvage must never hand back something the schema would not accept.
        bad = ("tool_use_failed <function=ProfileExtraction> "
               '{"age": "not-a-number", "intent": "nonsense"}')
        assert llm._salvage_structured(ProfileExtraction, Exception(bad)) is None

    def test_rejects_malformed_json(self):
        bad = "tool_use_failed <function=ProfileExtraction> {not json at all"
        assert llm._salvage_structured(ProfileExtraction, Exception(bad)) is None


class TestRetryHint:
    def test_reads_seconds_from_the_error_body(self):
        assert llm._suggested_wait(Exception(RATE_LIMITED)) == pytest.approx(6.65)

    def test_reads_milliseconds(self):
        assert llm._suggested_wait(Exception("try again in 25ms")) == pytest.approx(0.025)

    def test_returns_none_when_there_is_no_hint(self):
        assert llm._suggested_wait(Exception("boom")) is None


class TestRateLimitDetection:
    @pytest.mark.parametrize("message", [
        RATE_LIMITED,
        "429 Too Many Requests",
        "RESOURCE_EXHAUSTED: quota exceeded",
        "Rate limit reached",
    ])
    def test_recognises_rate_limits(self, message):
        assert llm._is_rate_limit(Exception(message))

    def test_does_not_flag_ordinary_errors(self):
        assert not llm._is_rate_limit(Exception("invalid api key"))
        assert not llm._is_rate_limit(Exception(TOOL_USE_FAILED))


class TestProviderChain:
    def test_no_provider_at_all_raises_a_readable_error(self, monkeypatch):
        # Ollama is the default provider and needs no key, so "unavailable" now
        # means no local server *and* no hosted credentials.
        monkeypatch.setattr(config, "GROQ_API_KEY", None)
        monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
        monkeypatch.setattr(llm, "_OLLAMA_UP", False)
        assert llm.active_provider() is None
        with pytest.raises(llm.NoProviderError, match="Ollama"):
            llm.call(lambda model: "never runs")

    def test_local_provider_needs_no_api_key(self, monkeypatch):
        monkeypatch.setattr(config, "GROQ_API_KEY", None)
        monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
        monkeypatch.setattr(llm, "_OLLAMA_UP", True)
        monkeypatch.setattr(config, "LLM_PROVIDER_CHAIN", ["ollama"])
        assert llm.active_provider() == "ollama"

    def test_falls_through_to_the_second_provider(self, monkeypatch):
        monkeypatch.setattr(config, "GROQ_API_KEY", "x")
        monkeypatch.setattr(config, "GOOGLE_API_KEY", "y")
        monkeypatch.setattr(config, "LLM_PROVIDER_CHAIN", ["groq", "gemini"])
        monkeypatch.setattr(llm, "_OLLAMA_UP", False)
        monkeypatch.setattr(llm, "_build", lambda spec, tier: spec.provider)
        monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

        seen: list[str] = []

        def flaky(model):
            seen.append(model)
            if model == "groq":
                raise RuntimeError("429 rate limit")
            return "ok"

        result, label = llm.call(flaky, retries=2)
        assert result == "ok"
        assert label.startswith("gemini")
        assert seen.count("groq") == 2, "should exhaust the primary before moving on"

    def test_retries_are_bounded(self, monkeypatch):
        monkeypatch.setattr(config, "GROQ_API_KEY", "x")
        monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
        monkeypatch.setattr(config, "LLM_PROVIDER_CHAIN", ["groq"])
        monkeypatch.setattr(llm, "_OLLAMA_UP", False)
        monkeypatch.setattr(llm, "_build", lambda spec, tier: spec.provider)
        monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

        calls = {"n": 0}

        def always_rate_limited(model):
            calls["n"] += 1
            raise RuntimeError("429 rate limit")

        with pytest.raises(llm.NoProviderError):
            llm.call(always_rate_limited, retries=3)
        assert calls["n"] == 3
