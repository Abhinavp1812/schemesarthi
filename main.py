"""Phase 6 - the web server.  Run:

    venv/Scripts/python -m uvicorn main:app --reload      ->  http://localhost:8000

Endpoints
  GET  /                 chat page
  POST /chat             {"message": "...", "session_id": null} -> answer + verdicts
  POST /chat/stream      same, but streams live progress (Server-Sent Events) - the UI uses this
  GET  /schemes/{slug}   one scheme + its recovered facets (so any verdict can be audited)
  GET  /health           counts + whether the LLM is configured

Protection before going public (every chat turn costs ~8 LLM calls):
  * per-IP limit: 15 messages / hour
  * global daily cap: 400 messages / day across everyone, so a bot can't run up the bill
"""

import json
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import config, db
from app.agent import chat, chat_stream

PER_IP_PER_HOUR = 15
GLOBAL_PER_DAY = 400

db.init_db()   # applies any pending column migrations before the first request
app = FastAPI(title="SchemeSarthi")
_ip_hits: dict[str, deque] = defaultdict(deque)
_day = {"date": time.strftime("%Y-%m-%d"), "count": 0}


def _rate_limit(ip: str) -> None:
    today = time.strftime("%Y-%m-%d")
    if _day["date"] != today:
        _day.update(date=today, count=0)
    if _day["count"] >= GLOBAL_PER_DAY:
        raise HTTPException(503, "Daily limit reached for the demo. Please try again tomorrow.")
    hits, now = _ip_hits[ip], time.time()
    while hits and now - hits[0] > 3600:      # forget requests older than 1 hour
        hits.popleft()
    if len(hits) >= PER_IP_PER_HOUR:
        raise HTTPException(429, "Too many messages. Please wait a while and try again.")
    hits.append(now)
    _day["count"] += 1


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=800)
    session_id: str | None = Field(default=None, max_length=64)
    is_reply: bool = False   # built from tapped quick-reply options: keep the reply language


def _client_ip(request: Request) -> str:
    # Behind a proxy (HF Spaces, Render) the real IP is in X-Forwarded-For.
    return (request.headers.get("x-forwarded-for") or request.client.host).split(",")[0].strip()


@app.post("/chat")
def chat_endpoint(body: ChatIn, request: Request):
    _rate_limit(_client_ip(request))
    return chat(body.message.strip(), body.session_id, body.is_reply)


@app.post("/chat/stream")
def chat_stream_endpoint(body: ChatIn, request: Request):
    """Server-Sent Events: one `data: {...}` line per finished step, then the result."""
    _rate_limit(_client_ip(request))

    def events():
        try:
            for event in chat_stream(body.message.strip(), body.session_id, body.is_reply):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:   # never leave the browser hanging on a broken stream
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)[:200]})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/schemes/{slug}")
def scheme(slug: str):
    with db.session() as conn:
        row = conn.execute("SELECT * FROM schemes WHERE slug=?", (slug,)).fetchone()
        if not row:
            raise HTTPException(404, "No such scheme")
        facets = conn.execute("SELECT identifier, value FROM scheme_facets WHERE slug=?",
                              (slug,)).fetchall()
    out = dict(row)
    out["facets"] = {}
    for f in facets:
        out["facets"].setdefault(f["identifier"], []).append(f["value"])
    out["url"] = f"{config.MYSCHEME_WEB}/{slug}"
    return out


@app.get("/health")
def health():
    with db.session() as conn:
        counts = db.counts(conn)
        counts["embedded_chunks"] = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE vector IS NOT NULL").fetchone()[0]
    return {"status": "ok", "model": config.CHAT_MODEL,
            "llm_configured": bool(config.AZURE_OPENAI_API_KEY),
            "messages_today": _day["count"], **counts}


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "app" / "ui.html").read_text(encoding="utf-8")
