"""FastAPI surface.

    POST /ask            one-shot question, optional structured profile
    POST /chat           multi-turn session; the agent may ask before answering
    POST /chat/reset     forget a session
    GET  /schemes        browse / filter the catalogue
    GET  /schemes/{slug} one scheme, including its recovered facets
    GET  /health         index counts, last sync report, dependency checks
    GET  /               the chat UI

`/ask` and `/chat` run the same graph. The difference is only whether state is
carried across turns, which keeps the eval harness (stateless, reproducible)
running the exact code path the UI uses.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from app import __version__, db, llm
from app.agent import graph as agent_graph
from app.agent import nodes
from app.models import (
    AskRequest,
    AskResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.rag import store as vector_store

log = logging.getLogger(__name__)
UI_DIR = Path(__file__).parent / "ui"


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    log.info("SchemeSarthi %s starting; provider=%s", __version__, llm.active_provider())

    # Loading bge-small takes ~30-45s the first time it is touched. Left lazy,
    # that cost lands on whichever unlucky user sends the first question. Warm
    # it on a background thread so startup is not blocked either.
    def _warm() -> None:
        try:
            from app.rag import embed

            embed.embed_query("warmup")
            log.info("embedding model warm")
        except Exception as exc:  # noqa: BLE001 - warmup is best-effort
            log.warning("embedding warmup failed: %s", exc)

    threading.Thread(target=_warm, name="embed-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="SchemeSarthi",
    version=__version__,
    description="Eligibility-aware search over Indian government welfare schemes.",
    lifespan=lifespan,
)


def _require_llm() -> None:
    """Fail fast when nothing is configured at all.

    Distinct from a provider call failing mid-turn. The nodes degrade around a
    rate limit or a timeout on purpose, but "no key anywhere" is a deployment
    error, and answering it with a cheerful fallback would hide a broken
    install behind a 200.
    """
    if llm.active_provider() is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM provider available. Either start Ollama and pull the model "
                "(ollama pull qwen2.5:7b-instruct), or set GROQ_API_KEY / "
                "GOOGLE_API_KEY in .env."
            ),
        )


def _to_response(state: dict, started: float) -> dict:
    return {
        "answer": state.get("answer", ""),
        "citations": nodes.citations_from(state),
        "verdicts": state.get("verdicts") or [],
        "profile": nodes.profile_of(state),
        "model_used": ", ".join(state.get("models_used") or []) or "none",
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "retrieval": state.get("retrieval_diagnostics") or {},
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Stateless question answering. Each call is an independent session."""
    started = time.perf_counter()
    _require_llm()
    try:
        state = agent_graph.run_turn(
            request.question,
            session_id=f"ask-{uuid.uuid4()}",
            profile=request.profile,
        )
    except llm.NoProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return AskResponse(**_to_response(state, started))


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Multi-turn. Pass the returned session_id back on the next message."""
    started = time.perf_counter()
    _require_llm()
    session_id = request.session_id or str(uuid.uuid4())
    try:
        state = agent_graph.run_turn(request.message, session_id=session_id)
    except llm.NoProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    payload = _to_response(state, started)
    return ChatResponse(
        **payload,
        session_id=state.get("session_id", session_id),
        awaiting_user_input=bool(state.get("awaiting_input")),
        questions=state.get("questions") or [],
    )


@app.post("/chat/reset")
def chat_reset(request: ChatRequest) -> dict:
    if not request.session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    agent_graph.reset_session(request.session_id)
    return {"status": "reset", "session_id": request.session_id}


@app.get("/schemes")
def list_schemes(
    q: str | None = Query(default=None, description="Substring match on scheme name"),
    state: str | None = None,
    level: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    clauses = ["retired = 0"]
    params: list = []
    if q:
        clauses.append("(name LIKE ? OR short_title LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    if state:
        clauses.append("state = ?")
        params.append(state)
    if level:
        clauses.append("level LIKE ?")
        params.append(f"{level}%")
    where = " AND ".join(clauses)

    with db.session() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM schemes WHERE {where}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT slug, name, short_title, level, state, ministry, brief_description "
            f"FROM schemes WHERE {where} ORDER BY name LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
    return {"total": total, "limit": limit, "offset": offset, "items": [dict(r) for r in rows]}


@app.get("/schemes/{slug}")
def get_scheme(slug: str) -> dict:
    with db.session() as conn:
        scheme = db.get_scheme(conn, slug)
        if scheme is None:
            raise HTTPException(status_code=404, detail=f"no scheme with slug {slug!r}")
        facets = db.scheme_facets(conn, slug)
        window = conn.execute(
            "SELECT age_min, age_max, age_min_observed, age_max_observed, disability_pct_min "
            "FROM schemes WHERE slug = ?",
            (slug,),
        ).fetchone()
    return {
        "scheme": scheme.model_dump(),
        "source_url": scheme.source_url,
        # Exposed deliberately: this is the recovered structured eligibility, and
        # being able to see it next to the prose is what makes a verdict auditable.
        "recovered_facets": facets,
        "age_window": dict(window) if window else {},
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    with db.session() as conn:
        stats = db.counts(conn)
        sync = db.last_sync(conn)

    chunks = vector_store.count()
    checks = {
        "database": stats["schemes"] > 0,
        "details_fetched": stats["schemes_with_detail"] > 0,
        "facets_recovered": stats["facet_rows"] > 0,
        "vector_index": chunks > 0,
        "llm_configured": llm.active_provider() is not None,
    }
    status = "ok" if all(checks.values()) else "degraded"
    return HealthResponse(
        status=status,
        version=__version__,
        schemes_indexed=stats["schemes_with_detail"],
        chunks_indexed=chunks,
        llm_provider=llm.active_provider(),
        last_sync=sync,
        checks={**checks, **stats},
    )


@app.get("/", response_model=None)
def home() -> FileResponse | JSONResponse:
    page = UI_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return JSONResponse({"service": "SchemeSarthi", "docs": "/docs"})
