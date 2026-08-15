"""Provider abstraction.

Design rule #1 of this project: nothing outside this module names a model. The
agent asks for a tier - `large` for reasoning, `small` for mechanical work - and
gets back a chat model. That rule paid for itself: moving the whole system from
Groq to local Ollama models was a change to this file and two config lines.

Three things here are load-bearing rather than decorative:

* **Local-first, with hosted fallback.** Ollama is the default provider because
  it has no quota - which is what makes a repeatable 500-pair eval possible at
  all. Groq and Gemini remain as fallback legs behind one env var.

* **Fallback across providers.** Hosted free tiers rate-limit. When one returns
  429 the call retries on the next provider instead of failing the request, and
  the backoff obeys the wait the server actually asked for.

* **Structured output that degrades gracefully.** Ollama constrains generation to
  the JSON schema, so invalid output is impossible. Hosted tool-calling has no
  such guarantee, so `structured()` carries a salvage path for the case where a
  provider rejects its own model's perfectly good JSON.

Both tiers currently resolve to the same local model - see `app/config.py` for
why that is a measured decision rather than an oversight.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError

from app import config

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

Tier = str  # "large" | "small"

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


@dataclass(frozen=True)
class ProviderSpec:
    provider: str
    large: str
    small: str

    def model_for(self, tier: Tier) -> str:
        return self.large if tier == "large" else self.small


def ollama_available() -> bool:
    """Is a local Ollama server reachable? Cached after the first check."""
    global _OLLAMA_UP
    if _OLLAMA_UP is None:
        try:
            import httpx

            httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=1.5).raise_for_status()
            _OLLAMA_UP = True
        except Exception:  # noqa: BLE001 - any failure means "not available"
            _OLLAMA_UP = False
    return _OLLAMA_UP


_OLLAMA_UP: bool | None = None


def _available_providers() -> list[ProviderSpec]:
    specs: list[ProviderSpec] = []
    for name in config.LLM_PROVIDER_CHAIN:
        if name == "groq" and config.GROQ_API_KEY:
            specs.append(ProviderSpec("groq", config.GROQ_MODEL_LARGE, config.GROQ_MODEL_SMALL))
        elif name == "gemini" and config.GOOGLE_API_KEY:
            specs.append(
                ProviderSpec("gemini", config.GEMINI_MODEL_LARGE, config.GEMINI_MODEL_SMALL)
            )
        elif name == "ollama" and ollama_available():
            specs.append(
                ProviderSpec("ollama", config.OLLAMA_MODEL_LARGE, config.OLLAMA_MODEL_SMALL)
            )
    return specs


def _build(spec: ProviderSpec, tier: Tier):
    key = (spec.provider, tier)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    model_name = spec.model_for(tier)
    if spec.provider == "groq":
        from langchain_groq import ChatGroq

        model = ChatGroq(
            model=model_name,
            temperature=config.LLM_TEMPERATURE,
            timeout=config.LLM_TIMEOUT_S,
            max_retries=0,  # retries are handled here, uniformly across providers
            api_key=config.GROQ_API_KEY,
        )
    elif spec.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=config.LLM_TEMPERATURE,
            timeout=config.LLM_TIMEOUT_S,
            max_retries=0,
            google_api_key=config.GOOGLE_API_KEY,
        )
    elif spec.provider == "ollama":
        from langchain_ollama import ChatOllama

        model = ChatOllama(
            model=model_name,
            temperature=config.LLM_TEMPERATURE,
            base_url=config.OLLAMA_BASE_URL,
            num_ctx=config.OLLAMA_NUM_CTX,
            # A local model is slower per token than a hosted one, and the
            # eligibility prompt is long, so the timeout has to be generous.
            client_kwargs={"timeout": max(config.LLM_TIMEOUT_S, 300)},
        )
    else:
        raise ValueError(f"unknown provider {spec.provider!r}")

    _MODEL_CACHE[key] = model
    return model


class NoProviderError(RuntimeError):
    """Raised when no provider has credentials, or all of them failed."""


def active_provider() -> str | None:
    specs = _available_providers()
    return specs[0].provider if specs else None


def describe(tier: Tier = "large") -> str:
    specs = _available_providers()
    return f"{specs[0].provider}:{specs[0].model_for(tier)}" if specs else "none"


def get_llm(tier: Tier = "large"):
    """The single entry point. Returns a LangChain chat model for `tier`."""
    specs = _available_providers()
    if not specs:
        raise NoProviderError(
            "No LLM provider available. Either start Ollama and pull the model "
            "(ollama pull qwen2.5:7b-instruct), or set GROQ_API_KEY / "
            "GOOGLE_API_KEY in .env."
        )
    return _build(specs[0], tier)


def _is_rate_limit(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    markers = ("429", "rate limit", "rate_limit", "quota", "resource_exhausted")
    return any(t in text for t in markers)


_RETRY_HINT = re.compile(r"try again in\s*([0-9.]+)\s*(ms|s\b|seconds)", re.IGNORECASE)


def _suggested_wait(exc: BaseException) -> float | None:
    """Groq's 429 body says exactly how long to wait; obey it.

    "Please try again in 6.65s" is far better information than an exponential
    backoff guess, and using it turns most rate-limit errors into a short pause
    instead of a failed request.
    """
    match = _RETRY_HINT.search(str(exc))
    if not match:
        return None
    value = float(match.group(1))
    return value / 1000 if match.group(2).lower() == "ms" else value


_FUNCTION_ENVELOPE = re.compile(r"<function=\w+>")


def _balanced_object(text: str, start: int) -> str | None:
    """Return the JSON object beginning at `text[start]`, brace-matched.

    A greedy regex is wrong here: the payload is embedded in a repr of the
    provider's error dict, so `\\{.*\\}` runs past the object's own closing brace
    and swallows the envelope's. Counting braces (while ignoring any inside
    strings) is the only way to find the real end.
    """
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _salvage_structured(schema: type[T], exc: BaseException) -> T | None:
    """Recover a valid object from a `tool_use_failed` error.

    Groq's smaller models routinely emit correct JSON in a non-standard
    `<function=Name> {...}` envelope, which Groq's own server-side parser then
    rejects with a 400 - while helpfully returning the generated text in
    `failed_generation`. The content is right there and already paid for, so
    parse it and validate it against the schema rather than throwing the turn
    away. Validation is what keeps this safe: a malformed salvage just fails.
    """
    text = str(exc)
    if "tool_use_failed" not in text and "failed_generation" not in text:
        return None

    starts = [
        text.find("{", match.end())
        for match in _FUNCTION_ENVELOPE.finditer(text)
    ]
    for start in starts:
        if start < 0:
            continue
        candidate = _balanced_object(text, start)
        if not candidate:
            continue
        # The payload sits inside a repr, so quotes may be escaped.
        variants = (candidate, candidate.replace("\\'", "'").replace('\\"', '"'))
        for variant in variants:
            try:
                return schema.model_validate_json(variant)
            except (ValidationError, ValueError):
                continue
    return None


def call(
    fn: Callable[[Any], T],
    tier: Tier = "large",
    *,
    retries: int | None = None,
) -> tuple[T, str]:
    """Run `fn(model)` with retry-then-fallback, returning (result, model_used).

    `fn` receives a chat model and does whatever it likes with it - plain
    invoke, or `.with_structured_output(...)`. Each provider gets `retries`
    attempts with exponential backoff and jitter; when they are exhausted we
    move to the next provider rather than surfacing the failure.
    """
    specs = _available_providers()
    if not specs:
        raise NoProviderError(
            "No LLM provider available. Either start Ollama and pull the model "
            "(ollama pull qwen2.5:7b-instruct), or set GROQ_API_KEY / "
            "GOOGLE_API_KEY in .env."
        )

    retries = config.LLM_MAX_RETRIES if retries is None else retries
    last_error: BaseException | None = None

    for spec in specs:
        model = _build(spec, tier)
        label = f"{spec.provider}:{spec.model_for(tier)}"
        for attempt in range(retries):
            try:
                return fn(model), label
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                last_error = exc
                if not _is_rate_limit(exc) and attempt >= 1:
                    # A non-rate-limit error twice in a row is a real problem
                    # with this provider; stop burning attempts on it.
                    log.warning("%s failed (%s), moving on", label, exc)
                    break
                hinted = _suggested_wait(exc)
                sleep_for = (
                    hinted + random.uniform(0, 0.4) if hinted is not None
                    else min(2 ** attempt, 15) + random.uniform(0, 0.75)
                )
                log.info("%s attempt %s/%s failed (%s); retry in %.1fs",
                         label, attempt + 1, retries, exc, sleep_for)
                time.sleep(sleep_for)
        log.warning("provider %s exhausted, falling back", spec.provider)

    raise NoProviderError(f"all providers failed; last error: {last_error}") from last_error


def structured(
    schema: type[T],
    messages: list,
    tier: Tier = "large",
    *,
    retries: int | None = None,
) -> tuple[T, str]:
    """Ask for a Pydantic object back and get one, or raise trying.

    Three strategies, in order, because tool-calling on small open models is
    not dependable enough to be the only one:

      1. Native tool calling - the fast path, and what the large model uses.
      2. **Salvage** - Groq answers `tool_use_failed` (HTTP 400) surprisingly
         often on 8B, while the error body carries the model's output and that
         output is usually *correct*. Parsing and validating it recovers the
         turn at zero extra cost or latency.
      3. JSON mode - a genuine retry with a different mechanism, which succeeds
         in cases where the tool-call envelope is the thing that keeps breaking.

    Before this, a `tool_use_failed` silently degraded the turn: the profile
    extractor fell back to searching the raw message, so a user who said
    "Maharashtra" got results for whatever state they mentioned last.
    """

    def run(model) -> T:
        try:
            return model.with_structured_output(schema).invoke(messages)
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit(exc):
                raise  # let `call` handle pacing; do not burn a second request
            if type(model).__name__ == "ChatOllama":
                # Ollama constrains generation to the JSON schema itself, so a
                # schema violation is not a thing that can happen. A failure here
                # is the server or the model being unavailable, and the repair
                # paths below - which exist for hosted tool-calling quirks -
                # would only obscure it.
                raise
            salvaged = _salvage_structured(schema, exc)
            if salvaged is not None:
                log.info("salvaged %s from a rejected tool call", schema.__name__)
                return salvaged
            # Groq rejects `response_format=json_object` unless the word "json"
            # appears somewhere in the messages, so the fallback has to add it.
            # Without this the fallback 400s and takes the whole turn with it -
            # a repair path that breaks more than it fixes.
            nudged = [*messages, HumanMessage(
                content="Respond with a single JSON object matching the required schema. "
                        "Output JSON only, with no surrounding prose."
            )]
            return model.with_structured_output(schema, method="json_mode").invoke(nudged)

    return call(run, tier=tier, retries=retries)


def text(messages: list, tier: Tier = "large", *, retries: int | None = None) -> tuple[str, str]:
    def run(model) -> str:
        response = model.invoke(messages)
        return response.content if isinstance(response.content, str) else str(response.content)

    return call(run, tier=tier, retries=retries)
