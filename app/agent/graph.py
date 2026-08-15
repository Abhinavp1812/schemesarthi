"""The LangGraph state machine.

                    ┌──────────────────┐
                    │ extract_profile  │  small model: facts + English query
                    └────────┬─────────┘
                             ▼
                    ┌──────────────────┐
                    │  check_missing   │  no model: a rule, not a guess
                    └────────┬─────────┘
              ┌──────────────┼───────────────┐
              ▼              ▼               ▼
        ┌──────────┐  ┌────────────┐   ┌───────────┐
        │ ask_user │  │  retrieve  │   │ smalltalk │
        └────┬─────┘  └─────┬──────┘   └─────┬─────┘
             │              ▼                │
             │      ┌───────────────┐        │
             │      │   assess      │  large model: the real reasoning
             │      └───────┬───────┘        │
             │              ▼                │
             │      ┌───────────────┐        │
             │      │ compose_answer│        │
             │      └───────┬───────┘        │
             └──────────────┴────────────────┴──► END

The conditional edge out of `check_missing` is the whole point: a vague opening
message earns a follow-up question, a specific one goes straight to retrieval.

Sessions are LangGraph checkpoints keyed by `session_id`, so the accumulated
profile survives between turns without the API holding conversation state.
"""

from __future__ import annotations

import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import AgentState
from app.models import UserProfile

_graph = None
_checkpointer: MemorySaver | None = None


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("extract_profile", nodes.extract_profile)
    builder.add_node("check_missing", nodes.check_missing)
    builder.add_node("ask_user", nodes.ask_user)
    builder.add_node("smalltalk", nodes.smalltalk)
    builder.add_node("retrieve", nodes.retrieve_node)
    builder.add_node("assess", nodes.assess_eligibility)
    builder.add_node("compose_answer", nodes.compose_answer)

    builder.add_edge(START, "extract_profile")
    builder.add_edge("extract_profile", "check_missing")
    builder.add_conditional_edges(
        "check_missing",
        nodes.route_after_check,
        {"ask_user": "ask_user", "retrieve": "retrieve", "smalltalk": "smalltalk"},
    )
    builder.add_edge("ask_user", END)
    builder.add_edge("smalltalk", END)
    builder.add_edge("retrieve", "assess")
    builder.add_edge("assess", "compose_answer")
    builder.add_edge("compose_answer", END)

    return builder


def get_graph():
    """Compiled graph with an in-process checkpointer.

    MemorySaver is deliberate for a free-tier deployment: sessions are short and
    a restart losing them is acceptable. Swapping in SqliteSaver is a one-line
    change if sessions ever need to outlive the process.
    """
    global _graph, _checkpointer
    if _graph is None:
        _checkpointer = MemorySaver()
        _graph = build_graph().compile(checkpointer=_checkpointer)
    return _graph


def run_turn(
    message: str,
    session_id: str | None = None,
    profile: UserProfile | None = None,
) -> dict:
    """One conversational turn. Returns the final state."""
    graph = get_graph()
    session_id = session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    inputs: dict = {
        "user_message": message,
        "session_id": session_id,
        # Reset per-turn fields so a previous turn's answer or verdicts can
        # never leak into this one via the checkpoint.
        "answer": "",
        "questions": [],
        "verdicts": [],
        "shortlist": [],
        "retrieval_diagnostics": {},
        "awaiting_input": False,
        "models_used": [],
        "errors": [],
        "force_search": False,
    }
    if profile is not None:
        stored = graph.get_state(config).values.get("profile") or {}
        existing = UserProfile(**stored) if stored else None
        merged = existing.merge(profile) if existing else profile
        inputs["profile"] = merged.model_dump()
        # Only a profile carrying real facts forces a search; an empty one is
        # indistinguishable from not passing one at all.
        inputs["force_search"] = len(profile.known_fields()) >= 2

    final = graph.invoke(inputs, config=config)

    history = list(final.get("history", []))
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": final.get("answer", "")})
    graph.update_state(config, {"history": history[-12:]})

    final["session_id"] = session_id
    return final


def reset_session(session_id: str) -> None:
    graph = get_graph()
    graph.update_state(
        {"configurable": {"thread_id": session_id}},
        {"profile": UserProfile().model_dump(), "history": [], "turn": 0, "asked_about": []},
    )


def render_mermaid() -> str:
    """Diagram source for the README - generated, so it cannot drift from code."""
    return get_graph().get_graph().draw_mermaid()
