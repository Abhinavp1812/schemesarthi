"""Central configuration. Everything tunable lives here, sourced from .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("SCHEMESARTHI_DATA", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# One file holds the schemes, the recovered facets and the vectors. The index
# is still fully rebuildable from the scheme rows; co-locating it just means
# there is one thing to back up and no second store to keep consistent.
DB_PATH = DATA_DIR / "schemes.db"

# --- LLM providers ---------------------------------------------------------
# The chain is tried in order; the first provider with credentials wins, and a
# provider that fails at call time falls through to the next one.
# Local-first by default. Ollama on a consumer GPU has no quota and no per-token
# cost, which is what makes a 500-pair evaluation sweep repeatable - the hosted
# free tiers hit a daily token cap long before a full run finishes. Hosted
# providers stay one env var away: LLM_PROVIDERS=ollama,groq,gemini adds them as
# fallback legs, in that order.
LLM_PROVIDER_CHAIN = [
    p.strip() for p in os.getenv("LLM_PROVIDERS", "ollama").split(",") if p.strip()
]

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

# Local inference. No key, no quota, no per-token cost - which is what makes a
# 500-call evaluation sweep practical; the hosted free tiers cap out long before
# a full run finishes. Ollama also constrains generation to the JSON schema
# directly, so malformed structured output is impossible rather than merely
# unlikely (see app/llm.py).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL_LARGE = os.getenv("OLLAMA_MODEL_LARGE", "qwen2.5:7b-instruct")
# Both tiers default to the SAME model, and that is a measured decision rather
# than laziness. The large/small split is the standard hosted-API cost
# optimisation - route mechanical work to a cheap model - but locally it stopped
# paying for itself on both counts:
#
#   * Quality: on the 500-pair eval the 3B answered "eligible" to 19% of
#     demonstrably ineligible people, against 0.7% for the 7B, and it dropped
#     `state` during extraction - the field that gates 4,000 of 4,200 schemes.
#   * VRAM: a 7B at Q4 with an 8k context is ~5.5 GB and the 3B ~2.3 GB. On an
#     8 GB card they do not comfortably coexist, so alternating small -> large
#     every single turn makes Ollama evict and reload, costing tens of seconds
#     per swap. One resident model is far faster end to end than two small ones.
#
# The tier split stays in the code because it still expresses intent, is still
# configurable, and is what the eval harness varies to produce that comparison.
OLLAMA_MODEL_SMALL = os.getenv("OLLAMA_MODEL_SMALL", "qwen2.5:7b-instruct")
# Long enough for the eligibility prompt (~3k tokens) plus its answer, and still
# comfortable inside 8 GB of VRAM alongside a 7B model at Q4.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# Two tiers: a big model for reasoning, a small fast one for mechanical work
# (profile extraction, query rewriting). Splitting these is what makes the
# Project-2 fine-tuning comparison meaningful.
GROQ_MODEL_LARGE = os.getenv("GROQ_MODEL_LARGE", "llama-3.3-70b-versatile")
GROQ_MODEL_SMALL = os.getenv("GROQ_MODEL_SMALL", "llama-3.1-8b-instant")
GEMINI_MODEL_LARGE = os.getenv("GEMINI_MODEL_LARGE", "gemini-2.0-flash")
GEMINI_MODEL_SMALL = os.getenv("GEMINI_MODEL_SMALL", "gemini-2.0-flash-lite")

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "4"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# --- Embeddings / vector store --------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "64"))

# --- Retrieval -------------------------------------------------------------
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "8"))
RETRIEVE_CANDIDATE_POOL = int(os.getenv("RETRIEVE_CANDIDATE_POOL", "60"))
# Sized against Groq's free tier, which caps the 70B model at 12,000 tokens per
# minute. Six schemes of criteria plus the profile lands near 3.5k tokens, so a
# conversation keeps moving instead of stalling on 429s. Raise it if you have
# paid quota - the retrieval stage already returns RETRIEVE_TOP_K.
MAX_ELIGIBILITY_CHECKS = int(os.getenv("MAX_ELIGIBILITY_CHECKS", "6"))
# Each scheme is judged in its own call (see nodes.assess_one for the numbers
# that forced that), so these run concurrently to keep a turn responsive.
ASSESS_WORKERS = int(os.getenv("ASSESS_WORKERS", "3"))
ELIGIBILITY_TEXT_CHARS = int(os.getenv("ELIGIBILITY_TEXT_CHARS", "1200"))

# --- myScheme source -------------------------------------------------------
MYSCHEME_BASE = "https://api.myscheme.gov.in"
MYSCHEME_SEARCH = f"{MYSCHEME_BASE}/search/v6/schemes"
MYSCHEME_DETAIL = f"{MYSCHEME_BASE}/schemes/v5/public/schemes"
MYSCHEME_WEB = "https://www.myscheme.gov.in/schemes"
# Public key the myscheme.gov.in front-end ships to every browser that loads the
# site; this crawler is a polite read-only consumer of the same public API.
MYSCHEME_API_KEY = os.getenv("MYSCHEME_API_KEY", "tYTy5eEhlu9rFjyxuCr7ra7ACp4dv1RH8gWuHTDc")
# CRAWL_DELAY_S is the *global* gap between sends, not a per-worker sleep, so
# the target rate is 1/delay regardless of concurrency.
#
# Measured, not guessed. ~30 req/s got 3,062 of 4,749 requests 429'd and earned
# a temporary block. The /search endpoint is throttled noticeably harder than
# /schemes detail - search 429'd on its very first request while detail was
# still answering cleanly. 4 req/s is comfortably under both, and the adaptive
# limiter widens it further if the server pushes back.
CRAWL_CONCURRENCY = int(os.getenv("CRAWL_CONCURRENCY", "3"))
CRAWL_DELAY_S = float(os.getenv("CRAWL_DELAY_S", "0.25"))
CRAWL_PAGE_SIZE = 100  # server rejects anything above this

# --- Observability ---------------------------------------------------------
LANGSMITH_ENABLED = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"


def has_llm_credentials() -> bool:
    return bool(GROQ_API_KEY or GOOGLE_API_KEY)
