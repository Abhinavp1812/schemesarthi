"""Graph nodes.

Each node does one thing and writes one part of the state. The interesting
decisions are which of them get an LLM and which do not:

* `extract_profile` runs on the **small** model. Pulling "60 saal ka hoon" into
  `age=60` is pattern work, not reasoning, and it is on the critical path of
  every single turn.
* `check_missing` uses **no model at all**. Deciding whether we know enough is a
  rule, and rules should not cost a network round-trip or be able to hallucinate.
* `assess_eligibility` runs on the **large** model, because judging a profile
  against a paragraph of criteria is the actual hard problem here.

Every node is defensive: an LLM failure degrades the turn, it does not 500 the
request. Someone asking about a widow pension gets a usable answer even when the
provider is rate-limiting us.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage

from app import llm
from app.agent import prompts
from app.agent.state import AgentState, ProfileExtraction, SchemeVerdict, VerdictBatch
from app.config import ASSESS_WORKERS, MAX_ELIGIBILITY_CHECKS, RETRIEVE_TOP_K
from app.models import Citation, EligibilityVerdict, UserProfile
from app.rag.retrieve import retrieve

log = logging.getLogger(__name__)

# Asked first because they eliminate the most schemes: state splits the
# catalogue roughly 4,000/700, and age and gender gate most of the rest.
CRITICAL_FIELDS = ["state", "age", "gender"]
FIELD_LABELS = {
    "state": "which state they live in",
    "age": "their age",
    "gender": "their gender",
    "caste": "their social category (General/SC/ST/OBC)",
    "annual_income": "their annual family income",
    "occupation": "what they do for a living",
}
MAX_QUESTION_TURNS = 2


def _history_text(history: list[dict], limit: int = 6) -> str:
    if not history:
        return ""
    lines = [f"{h['role']}: {h['content']}" for h in history[-limit:]]
    return "Conversation so far:\n" + "\n".join(lines)


def profile_of(state: AgentState) -> UserProfile:
    """State stores the profile as a plain dict; nodes want the model."""
    raw = state.get("profile") or {}
    if isinstance(raw, UserProfile):  # tolerated for direct callers and tests
        return raw
    try:
        return UserProfile(**raw)
    except Exception:  # noqa: BLE001
        return UserProfile()


def _card(retrieved) -> dict:
    """A retrieved scheme flattened to the fields later nodes actually read.

    Carrying the whole `Scheme` through the checkpoint would persist the full
    application process and reference list on every turn, for no benefit.
    """
    scheme = retrieved.scheme
    return {
        "slug": retrieved.slug,
        "name": retrieved.name,
        "score": retrieved.score,
        "source_url": scheme.source_url,
        "level": scheme.level,
        "state": scheme.state,
        "ministry": scheme.ministry,
        "eligibility_text": scheme.eligibility_text,
        "benefits": scheme.benefits,
        "exclusions": scheme.exclusions,
    }


# --------------------------------------------------------------------------

def extract_profile(state: AgentState) -> dict:
    """Message -> structured profile facts + an English search query.

    Extraction and query rewriting share one call. They need the same context
    and the same understanding of the message, so splitting them would double
    latency on the hot path to buy nothing.
    """
    message = state["user_message"]
    known = profile_of(state)

    # Only the facts we have, never a wall of UNKNOWN - see format_known_profile.
    context = _history_text(state.get("history", []))
    parts = [p for p in (context, prompts.format_known_profile(known)) if p]
    parts.append(f"Their new message:\n{message}")
    user_block = "\n\n".join(parts)

    try:
        extraction, model_used = llm.structured(
            ProfileExtraction,
            [SystemMessage(content=prompts.EXTRACT_SYSTEM), HumanMessage(content=user_block)],
            tier="small",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("profile extraction failed: %s", exc)
        # Fall back to searching the raw message. Worse retrieval, still an
        # answer - and the pre-filter simply stays wider.
        return {
            "profile": known.model_dump(),
            "intent": "find_schemes",
            "search_query": message,
            "models_used": state.get("models_used", []) + ["extract:failed"],
            "errors": state.get("errors", []) + [f"extract_profile: {exc}"],
        }

    merged = known.merge(extraction.to_profile())
    query = (extraction.search_query_en or "").strip() or message

    return {
        "profile": merged.model_dump(),
        "intent": extraction.intent,
        "search_query": query,
        "models_used": state.get("models_used", []) + [f"extract:{model_used}"],
    }


def check_missing(state: AgentState) -> dict:
    """Pure rule: do we know enough to give a useful answer yet?"""
    profile = profile_of(state)
    already_asked = set(state.get("asked_about", []))
    missing = [f for f in CRITICAL_FIELDS if getattr(profile, f, None) is None]
    # Never ask the same thing twice - if they did not answer, they do not want
    # to, and pestering is worse than a slightly wider search.
    askable = [f for f in missing if f not in already_asked]
    return {"questions": askable[:2], "turn": state.get("turn", 0) + 1}


def route_after_check(state: AgentState) -> str:
    # A caller that supplied a structured profile is asking for schemes, whatever
    # the message looks like. Without this, `/ask` with a full profile and a
    # vague question ("what can I get help with?") gets classified as small talk
    # and the profile is silently thrown away.
    force = bool(state.get("force_search"))
    if state.get("intent") == "general" and not force:
        return "smalltalk"
    askable = state.get("questions") or []
    profile = profile_of(state)
    missing_count = sum(1 for f in CRITICAL_FIELDS if getattr(profile, f, None) is None)
    # One clarifying round is helpful; three is an interrogation. We ask only
    # when the gap is genuinely wide (two or more of the big three unknown) and
    # only in the first couple of turns.
    if (
        state.get("intent") == "find_schemes"
        and not force
        and askable
        and missing_count >= 2
        and state.get("turn", 1) <= MAX_QUESTION_TURNS
    ):
        return "ask_user"
    return "retrieve"


def ask_user(state: AgentState) -> dict:
    fields = state.get("questions") or []
    wanted = ", ".join(FIELD_LABELS.get(f, f) for f in fields)
    user_block = (
        f"{_history_text(state.get('history', []))}\n\n"
        f"Their message: {state['user_message']}\n\n"
        f"Ask them for: {wanted}"
    ).strip()

    try:
        answer, model_used = llm.text(
            [SystemMessage(content=prompts.QUESTION_SYSTEM), HumanMessage(content=user_block)],
            tier="small",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("question generation failed: %s", exc)
        answer = f"To find the right schemes for you, could you tell me {wanted}?"
        model_used = "fallback"

    return {
        "answer": answer.strip(),
        "awaiting_input": True,
        "asked_about": list(set(state.get("asked_about", [])) | set(fields)),
        "models_used": state.get("models_used", []) + [f"ask:{model_used}"],
        "verdicts": [],
    }


def smalltalk(state: AgentState) -> dict:
    system = (
        "You are SchemeSarthi, an assistant for Indian government welfare schemes. "
        "Reply in one or two sentences, in the user's language. If they greeted you, "
        "greet them back and tell them you can find government schemes they qualify for "
        "if they tell you their state, age and what they need help with."
    )
    try:
        answer, model_used = llm.text(
            [SystemMessage(content=system), HumanMessage(content=state["user_message"])],
            tier="small",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("smalltalk failed: %s", exc)
        answer = (
            "I can help you find Indian government schemes you qualify for. "
            "Tell me your state, your age, and what kind of help you need."
        )
        model_used = "fallback"
    return {
        "answer": answer.strip(),
        "awaiting_input": False,
        "verdicts": [],
        "models_used": state.get("models_used", []) + [f"smalltalk:{model_used}"],
    }


def retrieve_node(state: AgentState) -> dict:
    profile = profile_of(state)
    query = state.get("search_query") or state["user_message"]
    result = retrieve(query, profile, top_k=RETRIEVE_TOP_K)
    log.info(
        "retrieval: %s candidates -> %s schemes (%sms)",
        result.candidate_count, len(result.schemes), result.latency_ms,
    )
    return {
        "shortlist": [_card(r) for r in result.schemes],
        "retrieval_diagnostics": result.as_diagnostics(),
    }


def assess_one(
    profile: UserProfile, card: dict, tier: str = "large"
) -> tuple[SchemeVerdict | None, str]:
    """Judge exactly ONE scheme against one profile.

    One scheme per call is a measured decision, not an oversight. Batching six
    schemes into a single request is the obvious way to save round-trips, and it
    is what this did first - but accuracy collapses. Same prompt, same model,
    same cases, varying only how many schemes share a call:

        batch of 1 -> 36/36 over-age applicants correctly rejected (100%)
        batch of 3 -> 21/36 (58%)
        batch of 6 -> 23/36 (64%)

    The model can do the task; it cannot do it six times inside one generation
    without the later judgements degrading into hedges. Locally each call is
    ~2s and they run concurrently, so the cost is a few seconds and the benefit
    is the difference between a usable verdict and a coin flip.
    """
    block = prompts.format_scheme_for_eligibility(1, card)
    user_block = (
        f"CITIZEN PROFILE:\n{prompts.format_profile(profile)}\n\n"
        f"SCHEME TO ASSESS:\n\n{block}\n\n"
        "Return exactly one verdict, using the slug shown."
    )
    batch, model_used = llm.structured(
        VerdictBatch,
        [SystemMessage(content=prompts.ELIGIBILITY_SYSTEM), HumanMessage(content=user_block)],
        tier=tier,
    )
    for verdict in batch.verdicts:
        if verdict.slug == card["slug"]:
            return verdict, model_used
    # A verdict for a slug we did not ask about is not evidence about this one.
    return (batch.verdicts[0] if len(batch.verdicts) == 1 else None), model_used


def assess_many(
    profile: UserProfile,
    cards: list[dict],
    workers: int = ASSESS_WORKERS,
    tier: str = "large",
) -> tuple[list[SchemeVerdict], list[str], int]:
    """One call per scheme, run concurrently. Returns (verdicts, models, failures).

    Shared by the agent and the eval harness on purpose - a harness that scores
    a different code path than production measures the wrong thing.
    """
    verdicts: list[SchemeVerdict] = []
    models: list[str] = []
    failures = 0

    def run(card: dict):
        try:
            return assess_one(profile, card, tier)
        except Exception as exc:  # noqa: BLE001 - one scheme must not sink the turn
            log.warning("eligibility failed for %s: %s", card.get("slug"), exc)
            return None, "failed"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for verdict, model_used in pool.map(run, cards):
            models.append(model_used)
            if verdict is None:
                failures += 1
            else:
                verdicts.append(verdict)
    return verdicts, models, failures


def assess_eligibility(state: AgentState) -> dict:
    """Judge each retrieved scheme against the profile, one call per scheme."""
    shortlist = (state.get("shortlist") or [])[:MAX_ELIGIBILITY_CHECKS]
    if not shortlist:
        return {"verdicts": []}

    profile = profile_of(state)
    raw_verdicts, models, failures = assess_many(profile, shortlist)

    if not raw_verdicts:
        exc = f"all {failures} eligibility calls failed"
        log.warning("eligibility assessment failed: %s", exc)
        # Degrade to "we found these, we could not verify them" rather than
        # dropping the schemes entirely.
        return {
            "verdicts": [
                EligibilityVerdict(
                    slug=c["slug"], scheme_name=c["name"], status="needs_more_info",
                    confidence=0.0, reason="Could not verify eligibility automatically.",
                    source_url=c["source_url"], benefits=c.get("benefits"),
                ).model_dump()
                for c in shortlist
            ],
            "models_used": state.get("models_used", []) + ["eligibility:failed"],
            "errors": state.get("errors", []) + [f"assess_eligibility: {exc}"],
        }

    by_slug = {c["slug"]: c for c in shortlist}
    verdicts: list[EligibilityVerdict] = []
    for verdict in raw_verdicts:
        match = by_slug.get(verdict.slug)
        if match is None:
            # The model returned a slug we never showed it. Dropping it is the
            # whole point of grounding - we will not cite something unverified.
            log.warning("verdict for unknown slug %r discarded", verdict.slug)
            continue

        status = verdict.status
        confidence = verdict.confidence
        cited_anything = bool(
            verdict.met_criteria or verdict.unmet_criteria or verdict.missing_info
        )
        # An "eligible" that quotes no criterion is an assertion with nothing
        # behind it, and it is the one direction where being wrong costs the
        # user a wasted trip. Measured at roughly one verdict in five, so this
        # is not a theoretical guard. Downgrade rather than drop: the scheme is
        # probably still relevant, we just will not call it a yes on no evidence.
        if not cited_anything:
            # An "eligible" quoting no criterion is an assertion with nothing
            # behind it, and it is the direction where being wrong costs the user
            # a wasted trip. Downgrade rather than drop: the scheme is probably
            # still relevant, we just will not call it a yes on no evidence.
            #
            # Deliberately one-sided. Applying the same rule to "not_eligible"
            # was tried and abandoned: rejections frequently cite nothing while
            # still being correct, so the guard converted good rejections into
            # hedges and made the system worse.
            log.info("verdict for %s cites no criteria (status=%s)", verdict.slug, status)
            confidence = min(confidence, 0.3)
            if status == "eligible":
                status = "needs_more_info"

        missing = verdict.missing_info
        if status == "needs_more_info" and not missing:
            missing = ["details the published criteria ask for but your profile does not cover"]

        verdicts.append(
            EligibilityVerdict(
                slug=verdict.slug,
                scheme_name=match["name"],
                status=status,
                confidence=confidence,
                met_criteria=verdict.met_criteria,
                unmet_criteria=verdict.unmet_criteria,
                missing_info=missing,
                reason=verdict.reason,
                source_url=match["source_url"],
                benefits=match.get("benefits"),
            )
        )

    order = {"eligible": 0, "needs_more_info": 1, "not_eligible": 2}
    verdicts.sort(key=lambda v: (order.get(v.status, 3), -v.confidence))

    used = sorted(set(models))
    return {
        "verdicts": [v.model_dump() for v in verdicts],
        "models_used": state.get("models_used", []) + [f"eligibility:{','.join(used)}"],
    }


def compose_answer(state: AgentState) -> dict:
    verdicts = [EligibilityVerdict(**v) for v in (state.get("verdicts") or [])]
    profile = profile_of(state)

    if not verdicts:
        return {
            "answer": (
                "I could not find schemes matching that. Try telling me your state, your age, "
                "and what kind of help you need - for example \"UP mein rehne wali 22 saal ki "
                "student ke liye scholarship\"."
            ),
            "awaiting_input": False,
        }

    lines = []
    for verdict in verdicts:
        benefit = (verdict.benefits or "").strip().replace("\n", " ")[:280]
        parts = [
            f"- {verdict.scheme_name}",
            f"  url: {verdict.source_url}",
            f"  verdict: {verdict.status} (confidence {verdict.confidence:.2f})",
            f"  why: {verdict.reason}",
        ]
        if verdict.met_criteria:
            parts.append(f"  meets: {'; '.join(verdict.met_criteria[:4])}")
        if verdict.unmet_criteria:
            parts.append(f"  fails: {'; '.join(verdict.unmet_criteria[:3])}")
        if verdict.missing_info:
            parts.append(f"  still needs: {'; '.join(verdict.missing_info[:3])}")
        if benefit:
            parts.append(f"  benefit: {benefit}")
        lines.append("\n".join(parts))

    user_block = (
        f"Their question: {state['user_message']}\n\n"
        f"Their profile:\n{prompts.format_profile(profile)}\n\n"
        f"Assessed schemes:\n" + "\n".join(lines)
    )

    try:
        answer, model_used = llm.text(
            [SystemMessage(content=prompts.ANSWER_SYSTEM), HumanMessage(content=user_block)],
            tier="large",
        )
        models = state.get("models_used", []) + [f"answer:{model_used}"]
    except Exception as exc:  # noqa: BLE001
        log.warning("answer composition failed: %s", exc)
        answer = _fallback_answer(verdicts)
        models = state.get("models_used", []) + ["answer:failed"]

    return {"answer": answer.strip(), "awaiting_input": False, "models_used": models}


def _fallback_answer(verdicts: list[EligibilityVerdict]) -> str:
    """A useful answer with no LLM at all - the verdicts are already structured."""
    eligible = [v for v in verdicts if v.status == "eligible"]
    maybe = [v for v in verdicts if v.status == "needs_more_info"]
    parts: list[str] = []
    if eligible:
        parts.append("You look eligible for:")
        parts += [f"- [{v.scheme_name}]({v.source_url}) - {v.reason}" for v in eligible[:5]]
    if maybe:
        parts.append("\nPossibly eligible, but these need more details:")
        parts += [
            f"- [{v.scheme_name}]({v.source_url}) - needs "
            f"{', '.join(v.missing_info[:2]) or 'more information'}"
            for v in maybe[:4]
        ]
    if not parts:
        parts.append("No schemes clearly matched your profile.")
    parts.append(
        "\nThis is based on the criteria published on myScheme; the department makes the "
        "final decision."
    )
    return "\n".join(parts)


def citations_from(state: AgentState) -> list[Citation]:
    """Cite only schemes that actually got a verdict, never the raw shortlist."""
    shortlist = state.get("shortlist") or []
    cited = {v.get("slug") for v in (state.get("verdicts") or [])}
    return [
        Citation(
            slug=c["slug"], scheme_name=c["name"], source_url=c["source_url"],
            level=c.get("level"), state=c.get("state"),
        )
        for c in shortlist
        if not cited or c["slug"] in cited
    ]
