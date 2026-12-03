"""The ONLY file that talks to the LLM. Everything else calls these 3 functions.

Backend: Azure AI Foundry through its OpenAI-compatible v1 API, so this is the
normal `openai` library pointed at a different URL. Moving back to OpenAI
directly would change only `client()`.
"""

from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from app import config

T = TypeVar("T", bound=BaseModel)

_client = None


def client() -> OpenAI:
    """Create the client once, then reuse it."""
    global _client
    if _client is None:
        if not (config.AZURE_OPENAI_API_KEY and config.AZURE_OPENAI_ENDPOINT):
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY missing. Put them in .env."
            )
        _client = OpenAI(
            base_url=f"{config.AZURE_OPENAI_ENDPOINT}/openai/v1/",
            api_key=config.AZURE_OPENAI_API_KEY,
            # On "too many requests" (429) or a temporary server error the
            # library waits and retries by itself, up to 3 times.
            max_retries=3,
            timeout=90,
        )
    return _client


# How long the model "thinks" before answering, per call.
#   minimal - mechanical jobs: pull facts out of a message, phrase a question,
#             write up verdicts that are already decided. Fast (~2-4s).
#   low     - real judgement: is THIS person eligible under THIS text? (default)
# Thinking time is the biggest latency cost of a reasoning model, so it is
# spent only where it buys accuracy.


def text(system: str, user: str, effort: str | None = None) -> str:
    """Ask a question, get a plain-text answer."""
    response = client().responses.create(
        model=config.CHAT_MODEL,
        instructions=system,                       # who the AI is / the rules
        input=user,                                # the actual question
        reasoning={"effort": effort or config.REASONING_EFFORT},
    )
    return response.output_text


def structured(schema: type[T], system: str, user: str, effort: str | None = None) -> T:
    """Ask the model to fill in a Pydantic class. Returns a ready Python object.

    "Structured Outputs": the API forces the answer to match the JSON schema of
    `schema`, so we never parse messy text.

    One exception, found by the eval: now and then the model REFUSES with a plain
    sentence ("I'm sorry, but I cannot assist with that request.") instead of
    JSON - 3 of 200 eligibility calls, all harmless welfare questions. A refusal
    is random, not a verdict, so we ask once more before giving up.
    """
    last_error = None
    for _ in range(2):
        try:
            response = client().responses.parse(
                model=config.CHAT_MODEL,
                instructions=system,
                input=user,
                reasoning={"effort": effort or config.REASONING_EFFORT},
                text_format=schema,                # <- "your answer MUST match this shape"
            )
        except ValidationError as exc:             # a refusal sentence instead of JSON
            last_error = exc
            continue
        if response.output_parsed is not None:
            return response.output_parsed
        last_error = RuntimeError("Model returned no structured output (refusal or empty).")
    raise last_error


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors (lists of numbers). Similar meaning -> similar numbers."""
    response = client().embeddings.create(
        model=config.EMBED_MODEL,
        input=texts,                    # many texts in ONE request = faster
        dimensions=config.EMBED_DIM,    # 512 numbers per text
    )
    return [item.embedding for item in response.data]
