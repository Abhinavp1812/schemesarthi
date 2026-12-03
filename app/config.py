"""All settings in one place, read from the .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # copies the lines from .env into environment variables

ROOT = Path(__file__).resolve().parent.parent      # the sarthi-app folder
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)        # create data/ if missing
DB_PATH = DATA_DIR / "schemes.db"                  # our SQLite database file

# --- LLM: Azure AI Foundry, OpenAI-compatible "v1" API ---------------------
# Azure exposes the same API shape as OpenAI at <resource>/openai/v1/, so we
# use the normal `openai` library and only change the base URL + key.
# The "model" we send is the DEPLOYMENT NAME chosen in the Azure portal.
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
EMBED_DIM = int(os.getenv("EMBED_DIM", "512"))   # 512 numbers per text: small DB, still accurate

# gpt-5-mini is a *reasoning* model: it thinks before answering. It does not
# accept `temperature`. Instead we control how long it thinks.
# "low" = fast and cheap; enough for extraction and eligibility checks.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")

# --- myScheme public API (the data source) --------------------------------
MYSCHEME_BASE = "https://api.myscheme.gov.in"
MYSCHEME_SEARCH = f"{MYSCHEME_BASE}/search/v6/schemes"          # faceted search
# One scheme's full text. Was v5 until late 2026; v5 now answers HTTP 500 for
# every slug while v6 returns the same payload shape. Government APIs move
# without notice - this is why a weekly re-sync matters.
MYSCHEME_DETAIL = f"{MYSCHEME_BASE}/schemes/v6/public/schemes"
MYSCHEME_WEB = "https://www.myscheme.gov.in/schemes"
# The public key the myscheme.gov.in website itself sends from every visitor's
# browser. We are a polite, read-only user of the same public API.
MYSCHEME_API_KEY = os.getenv("MYSCHEME_API_KEY", "tYTy5eEhlu9rFjyxuCr7ra7ACp4dv1RH8gWuHTDc")

# Politeness. 0.25s between sends = at most 4 requests/second for the WHOLE
# crawler (not per worker). The original project learned this the hard way:
# ~30 req/s got 3,062 requests rejected with HTTP 429 and a temporary block.
CRAWL_DELAY_S = float(os.getenv("CRAWL_DELAY_S", "0.25"))
CRAWL_WORKERS = int(os.getenv("CRAWL_WORKERS", "3"))
PAGE_SIZE = 100   # the search API refuses pages bigger than 100
