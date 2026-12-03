"""Phase 5 - the agent: a LangGraph state machine.

    extract ──► check_missing ──┬──► ask_user ───────────────────────► END
                                ├──► smalltalk ──────────────────────► END
                                └──► retrieve ─► assess ─► answer ───► END
                                                              │
                     answer also returns 1-3 follow-up questions (tap-to-answer).
                     The reply is a "give_details" turn: the SAME search is re-run
                     with the richer profile, so "maybe" verdicts flip to yes/no.

Which steps use the LLM, and which deliberately DON'T:
  extract        LLM   "60 saal ka hoon, UP" -> {age: 60, state: Uttar Pradesh}
  check_missing  RULE  "do we know state/age/gender?" A rule can't hallucinate.
  retrieve       CODE  Phase 4 search (SQL pre-filter + BM25 + vectors + RRF)
  assess         LLM   ONE call PER SCHEME, run in parallel. The original
                       project measured this: 6 schemes per call = 64% of
                       ineligible people correctly rejected; 1 per call = 100%.
  answer         LLM   writes the opening + what each eligible scheme gives, and
                       proposes questions; CODE builds the links and picks questions

The profile lives in the graph's STATE, saved per session_id by a checkpointer,
so turn 2 ("main 45 ki hoon") is merged into what turn 1 already told us.
"""

import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app import config, db, llm, prompts
from app.facets import Profile, age_is_uncertain
from app.search import find_by_name, search

CRITICAL = ["state", "age", "gender"]   # the three facts that remove the most schemes
ASK_LABELS = {"state": "which state they live in", "age": "their age", "gender": "their gender"}
TOP_K = 8          # schemes retrieved
MAX_ASSESS = 6     # schemes judged per turn (each one = one LLM call)


# --- allowed values come from the crawled facets, so they always match -----

def _facet_values(identifier: str) -> list[str]:
    with db.session() as conn:
        rows = conn.execute(
            "SELECT DISTINCT value FROM scheme_facets WHERE identifier=? AND value NOT IN "
            "('All', 'Both') ORDER BY value", (identifier,)).fetchall()
    return [r["value"] for r in rows]


_ALLOWED: dict[str, list[str]] = {}


def allowed() -> dict[str, list[str]]:
    if not _ALLOWED:
        _ALLOWED.update({
            "state": sorted(set(_facet_values("beneficiaryState")) | {"Ladakh"}),
            "caste": _facet_values("caste"),
            "occupation": _facet_values("occupation"),
            "marital_status": _facet_values("maritalStatus"),
            "employment_status": _facet_values("employmentStatus"),
        })
    return _ALLOWED


# --- what the LLM must return (Structured Outputs) -------------------------

class Extraction(BaseModel):
    intent: Literal["find_schemes", "scheme_info", "give_details", "general"]
    search_query_en: str
    scheme_name: str | None     # only for scheme_info: the scheme they named ("PM Kisan")
    age: int | None
    gender: Literal["Male", "Female", "Transgender"] | None
    state: str | None
    caste: str | None
    annual_income: int | None
    occupation: str | None
    residence: Literal["Rural", "Urban"] | None
    marital_status: str | None
    employment_status: str | None
    is_student: bool | None
    is_bpl: bool | None
    is_minority: bool | None
    is_disabled: bool | None
    disability_percentage: int | None
    is_government_employee: bool | None
    # What a student is studying NOW. Decides pre-matric vs post-matric vs
    # technical schemes, so a college student isn't offered class 9-10 schemes.
    education_level: Literal["Class 1-8", "Class 9-10", "Class 11-12", "ITI/Diploma",
                             "Undergraduate", "Postgraduate", "PhD", "Not studying"] | None
    # Facts with no field of their own ("only girl child", "first year B.Tech").
    # Without this, answering the agent's follow-up question changed nothing.
    other_facts: list[str]


class Verdict(BaseModel):
    # Evidence BEFORE the decision: the model writes fields in this order, so
    # it has to list the criteria it checked before it commits to a status.
    met_criteria: list[str]
    unmet_criteria: list[str]
    missing_info: list[str]
    reason: str
    status: Literal["eligible", "not_eligible", "needs_more_info"]
    confidence: float


class Question(BaseModel):
    fact: str             # short English key, e.g. "class 12 percentage" (used to never re-ask)
    question: str         # in the reply language
    options: list[str]    # 2-5 tap-to-answer choices in the reply language; [] = free text


class FollowUp(Question):
    settles: list[int]    # numbers of the MAYBE schemes this one fact would decide


class AskOut(BaseModel):
    text: str             # one short line: why we ask
    questions: list[Question]


def _clean_options(options: list[str]) -> list[str]:
    # a tap answer longer than this is an instruction, not an answer
    return [o.strip() for o in options if 0 < len(o.strip()) <= 40][:5]


class Gets(BaseModel):
    scheme_name: str      # copied exactly from the list (a NUMBER here got mixed up once)
    gets: str             # what they get, short, in the reply language ("Rs 400 har mahine")


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SMALL_NUMBERS = " " + " ".join(str(i) for i in range(21))   # "3 schemes", "har 4 mahine"


def grounded(claim: str, source: str) -> bool:
    """Every number in `claim` must appear in `source`.
    Found when the model wrote PM-KISAN's "Rs 6,000 a year" next to Kisan Vikas
    Patra, a savings certificate. A wrong amount is the worst lie this app can tell,
    so an amount we can't find in that scheme's own benefit text is not shown."""
    norm = lambda s: {n.replace(",", "") for n in _NUM.findall(s)}
    return norm(claim) <= norm(source)


def drop_ungrounded_sentences(text: str, source: str) -> str:
    """Same rule for the free-text opening: a sentence quoting a number found in no
    scheme's text, the message or the profile is dropped. Small counts ("3 schemes")
    are always fine."""
    source += _SMALL_NUMBERS
    parts = re.split(r"(?<=[.!?।])\s+", text.strip())
    return " ".join(p for p in parts if grounded(p, source))


class Reply(BaseModel):
    opening: str
    eligible: list[Gets]
    questions_intro: str  # one short line above the questions, in the reply language
    questions: list[FollowUp]


MAX_QUESTIONS = 3
# Added by the code age guard. Not something the citizen can answer (the gap is in
# the PORTAL's data), so it is shown on the card but never turned into a question.
AGE_GUARD_NOTE = "exact age limit (your age is near the scheme's limit)"


def pick_questions(questions: list[FollowUp], n_maybe: int, already_asked: list[str],
                   limit: int = MAX_QUESTIONS) -> list[dict]:
    """The model PROPOSES questions; code decides which are worth asking.
    A question that settles no real 'maybe' scheme is noise, one we asked before
    is nagging, and the ones that decide the most schemes go first."""
    seen = {a.strip().lower() for a in already_asked}
    picked = []
    for q in questions:
        key = q.fact.strip().lower()
        settles = sorted({i for i in q.settles if 1 <= i <= n_maybe})
        if not key or not q.question.strip() or not settles or key in seen:
            continue
        seen.add(key)
        picked.append({"fact": q.fact.strip(), "question": q.question.strip(),
                       "options": _clean_options(q.options),
                       "settles": settles})
    picked.sort(key=lambda q: -len(q["settles"]))     # stable: ties keep the model's order
    return picked[:limit]


class State(TypedDict, total=False):
    # only plain JSON in here, so any checkpointer (memory, SQLite) can save it
    message: str
    language: str
    profile: dict
    history: list[dict]
    asked: list[str]
    asked_facts: list[str]
    questions: list[dict]
    questions_intro: str
    turn: int
    intent: str
    query: str
    focus: str | None
    focus_found: bool | None
    missing: list[str]
    shortlist: list[dict]
    pool_size: int
    verdicts: list[dict]
    answer: str
    errors: list[str]


def redundant_fact(fact: str, profile: dict) -> bool:
    """'age 50' or 'resident of Uttar Pradesh' when age/state are already fields:
    a short note that only repeats a field value adds noise (and duplicate chips)."""
    text = fact.lower()
    if len(text.split()) > 5:
        return False
    return any(isinstance(v, (int, str)) and not isinstance(v, bool) and len(str(v)) >= 2
               and str(v).lower() in text for k, v in profile.items() if k != "other_facts")


# --- nodes -----------------------------------------------------------------

def extract(state: State) -> dict:
    known = state.get("profile") or {}
    history = "\n".join(f"{h['role']}: {h['content']}" for h in (state.get("history") or [])[-6:])
    user = "\n\n".join(p for p in [
        f"Conversation so far:\n{history}" if history else "",
        f"Already known (keep unless they correct it):\n{prompts.profile_block(known, False)}"
        if any(v not in (None, []) for v in known.values()) else "",
        f"Their new message:\n{state['message']}",
    ] if p)
    a = allowed()
    system = prompts.EXTRACT.format(
        states=", ".join(a["state"]), castes=", ".join(a["caste"]),
        occupations=", ".join(a["occupation"]), marital=", ".join(a["marital_status"]),
        employment=", ".join(a["employment_status"]))
    try:
        ex = llm.structured(Extraction, system, user, effort="minimal")
    except Exception as exc:   # LLM down -> still search on the raw message
        return {"intent": "find_schemes", "query": state["message"],
                "errors": (state.get("errors") or []) + [f"extract: {exc}"]}

    new = ex.model_dump(exclude={"intent", "search_query_en", "other_facts", "scheme_name"})
    for field, values in a.items():          # drop anything not EXACTLY a facet value
        if new.get(field) is not None and new[field] not in values:
            new[field] = None
    merged = {**known, **{k: v for k, v in new.items() if v is not None}}
    facts = list(known.get("other_facts") or [])
    facts += [f.strip() for f in ex.other_facts
              if f.strip() and f.strip() not in facts and not redundant_fact(f, merged)]
    merged["other_facts"] = facts[-12:]
    query = ex.search_query_en.strip() or state["message"]
    intent, focus = ex.intent, None
    if intent == "scheme_info" and (ex.scheme_name or "").strip():
        focus = ex.scheme_name.strip()          # the one scheme they asked about
    if intent == "give_details":
        # They're answering our questions, not asking for something new. Re-run
        # the SAME search with the richer profile, so the "maybe" schemes they
        # just gave facts for get re-judged instead of being swapped for others.
        intent = "find_schemes"
        query = state.get("query") or query
        focus = state.get("focus")
    return {"profile": merged, "intent": intent, "query": query, "focus": focus}


def check_missing(state: State) -> dict:
    profile, asked = state.get("profile") or {}, set(state.get("asked") or [])
    missing = [f for f in CRITICAL if profile.get(f) is None and f not in asked]
    return {"missing": missing[:2], "turn": (state.get("turn") or 0) + 1}


def route(state: State) -> str:
    if state.get("intent") == "general":
        return "smalltalk"
    profile = state.get("profile") or {}
    unknown = sum(profile.get(f) is None for f in CRITICAL)
    # Ask only when 2+ of the big three are unknown, only in the first 2 turns,
    # and never the same question twice. One question helps; three is an interrogation.
    if state.get("missing") and unknown >= 2 and (state.get("turn") or 1) <= 2:
        return "ask_user"
    return "retrieve"


def ask_user(state: State) -> dict:
    wanted = ", ".join(ASK_LABELS[f] for f in state["missing"])
    user = f"REPLY LANGUAGE: {state['language']}\nTheir message: {state['message']}\nAsk for: {wanted}"
    try:
        out = llm.structured(AskOut, prompts.ASK, user, effort="minimal")
        answer = out.text
        questions = [{"fact": q.fact.strip(), "question": q.question.strip(),
                      "options": _clean_options(q.options)}
                     for q in out.questions[:len(state["missing"])] if q.question.strip()]
    except Exception:
        answer, questions = f"To find schemes you can actually get, please tell me {wanted}.", []
    return {"answer": answer.strip(), "verdicts": [], "shortlist": [],
            "questions": questions, "questions_intro": "",
            "asked": sorted(set(state.get("asked") or []) | set(state["missing"]))}


def smalltalk(state: State) -> dict:
    try:
        answer = llm.text(prompts.SMALLTALK,
                          f"REPLY LANGUAGE: {state['language']}\nMessage: {state['message']}",
                          effort="minimal")
    except Exception:
        answer = "Namaste! Tell me your state, age and what help you need, and I'll find schemes for you."
    return {"answer": answer.strip(), "verdicts": [], "shortlist": []}


def retrieve(state: State) -> dict:
    result = search(state["query"], Profile(**{k: v for k, v in (state.get("profile") or {}).items()
                                               if k in Profile.model_fields}), top_k=TOP_K)
    focus_found = None
    if state.get("focus"):
        # "Tell me about PM Kisan": find THAT scheme by name, WITHOUT the pre-filter -
        # if they can't get it, the honest answer is "no, because...", not silence.
        named = find_by_name(state["focus"], (state.get("profile") or {}).get("state"))
        focus_found = named is not None
        if named:
            rest = [r for r in result["results"] if r["slug"] != named["slug"]]
            result["results"] = [{**named, "asked_about": True}] + rest[:MAX_ASSESS - 1]
    with db.session() as conn:
        extra = {r["slug"]: r["exclusions"] for r in conn.execute(
            f"SELECT slug, exclusions FROM schemes WHERE slug IN "
            f"({','.join('?' * len(result['results']))})", [r["slug"] for r in result["results"]])}
    shortlist = [{**r, "exclusions": extra.get(r["slug"]),
                  "url": f"{config.MYSCHEME_WEB}/{r['slug']}"} for r in result["results"]]
    return {"shortlist": shortlist, "pool_size": result["pool_size"], "focus_found": focus_found}


def judge(profile: dict, scheme: dict) -> Verdict:
    """ONE scheme, ONE call. Also used by the Phase 7 evaluation, so the eval
    measures exactly the code path users get."""
    user = (f"CITIZEN PROFILE:\n{prompts.profile_block(profile)}\n\n"
            f"SCHEME:\n{prompts.scheme_block(scheme)}")
    v = llm.structured(Verdict, prompts.ELIGIBILITY, user)
    # An "eligible" that quotes no criterion is a claim with no evidence, and
    # the costly direction to be wrong. Downgrade it instead of trusting it.
    if v.status == "eligible" and not v.met_criteria:
        v.status, v.confidence = "needs_more_info", min(v.confidence, 0.3)
    # Deterministic age guard. Many scheme texts never mention age, but the
    # portal's age facet does. If the person's age sits in the uncertain gap
    # around the portal's limit, code - not the model - refuses a confident yes.
    if v.status == "eligible" and age_is_uncertain(profile.get("age"), scheme.get("age_min"),
                                                   scheme.get("age_max")):
        v.status = "needs_more_info"
        v.missing_info = v.missing_info + [AGE_GUARD_NOTE]
        v.reason += " Your age is close to this scheme's age limit, so check the exact limit."
    return v


def assess(state: State) -> dict:
    schemes = (state.get("shortlist") or [])[:MAX_ASSESS]
    profile = state.get("profile") or {}

    def run(s):
        try:
            return {**judge(profile, s).model_dump(), "slug": s["slug"], "name": s["name"],
                    "url": s["url"], "benefits": (s.get("benefits") or "")[:600],
                    "asked_about": bool(s.get("asked_about"))}
        except Exception as exc:
            return {"slug": s["slug"], "name": s["name"], "url": s["url"], "status": "needs_more_info",
                    "reason": "Could not verify automatically.", "confidence": 0.0,
                    "met_criteria": [], "unmet_criteria": [], "missing_info": [], "error": str(exc),
                    "asked_about": bool(s.get("asked_about"))}

    with ThreadPoolExecutor(max_workers=6) as pool:   # 6 calls at once, not one after another
        verdicts = list(pool.map(run, schemes))
    order = {"eligible": 0, "needs_more_info": 1, "not_eligible": 2}
    # the scheme they asked about first, then the ones they can get
    verdicts.sort(key=lambda v: (not v.get("asked_about"), order[v["status"]], -v["confidence"]))
    return {"verdicts": verdicts}


def answer(state: State) -> dict:
    verdicts = state.get("verdicts") or []
    if not verdicts:
        return {"answer": "I couldn't find matching schemes. Tell me your state, age and what "
                          "help you need, e.g. \"UP ki 22 saal ki student, scholarship chahiye\"."}
    maybes = [v for v in verdicts if v["status"] == "needs_more_info"]
    yes = [v for v in verdicts if v["status"] == "eligible"]
    lines = []
    for v in verdicts:
        tag = (f"MAYBE #{maybes.index(v) + 1}" if v in maybes else
               f"ELIGIBLE #{yes.index(v) + 1}" if v in yes else "not_eligible")
        needs = [m for m in v.get("missing_info") or [] if m != AGE_GUARD_NOTE][:4]
        if AGE_GUARD_NOTE in (v.get("missing_info") or []):
            needs.append("NOT A QUESTION: age is near the limit, tell them to check the scheme page")
        if v.get("asked_about"):
            tag += ", THEY ASKED ABOUT THIS ONE"
        lines.append(
            f"- [{tag}] {v['name']} | url: {v['url']} | why: {v['reason']}"
            + (f" | still needs: {'; '.join(needs)}" if needs else "")
            + (f" | benefit: {v['benefits'][:500]}" if v.get("benefits") else ""))
    asked_facts = state.get("asked_facts") or []
    user = (f"REPLY LANGUAGE: {state['language']}\nTheir question: {state['message']}\n\n"
            f"Profile:\n{prompts.profile_block(state.get('profile') or {}, False)}\n\n"
            f"Facts we already asked about (never ask again): {', '.join(asked_facts) or 'none'}\n\n"
            + (f"NOTE: they asked about \"{state['focus']}\", but no scheme by that name is in the "
               f"myScheme data. Say so plainly in the opening (it may be a savings/insurance "
               f"product or listed under another name), then mention the other matches.\n\n"
               if state.get("focus") and state.get("focus_found") is False else "") +
            f"Assessed schemes:\n" + "\n".join(lines))
    try:
        reply = llm.structured(Reply, prompts.ANSWER, user, effort="minimal")
        # The model says WHAT each eligible scheme gives; code writes the line and
        # the link, so a scheme they can claim is never dropped or mis-linked.
        gets = {g.scheme_name.strip().lower(): g.gets.strip() for g in reply.eligible}
        lines_out = []
        for v in yes:
            g = gets.get(v["name"].strip().lower(), "")
            ok = g and grounded(g, (v.get("benefits") or "") + _SMALL_NUMBERS)
            lines_out.append(f"\n- [{v['name']}]({v['url']})" + (f" - {g}" if ok else ""))
        facts_source = " ".join([state["message"], str(state.get("profile") or {})]
                                + [v.get("benefits") or "" for v in verdicts])
        text = drop_ungrounded_sentences(reply.opening, facts_source) + "".join(lines_out)
        intro = reply.questions_intro
        questions = pick_questions(reply.questions, len(maybes), asked_facts)
    except Exception:   # no LLM: the verdicts are already structured, list them
        text = "\n".join(f"- [{v['name']}]({v['url']}): {v['status']} - {v['reason']}"
                         for v in verdicts)
        intro, questions = "", []
    for q in questions:   # names, so the UI can say WHICH schemes an answer decides
        q["settles_names"] = [maybes[i - 1]["name"] for i in q["settles"]]
    return {"answer": text.strip(), "questions_intro": intro.strip() if questions else "",
            "questions": questions,
            "asked_facts": (asked_facts + [q["fact"] for q in questions])[-20:]}


# --- wiring ----------------------------------------------------------------

def build():
    g = StateGraph(State)
    for name, fn in [("extract", extract), ("check_missing", check_missing), ("ask_user", ask_user),
                     ("smalltalk", smalltalk), ("retrieve", retrieve), ("assess", assess),
                     ("answer", answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "extract")
    g.add_edge("extract", "check_missing")
    g.add_conditional_edges("check_missing", route,
                            {"ask_user": "ask_user", "smalltalk": "smalltalk", "retrieve": "retrieve"})
    g.add_edge("retrieve", "assess")
    g.add_edge("assess", "answer")
    for last in ("ask_user", "smalltalk", "answer"):
        g.add_edge(last, END)
    # MemorySaver: sessions live in RAM. A restart forgets them - fine for a demo;
    # SqliteSaver is a one-line swap if they must survive restarts.
    return g.compile(checkpointer=MemorySaver())


_graph = None


def _step_event(node: str, update: dict) -> dict | None:
    """Turn one finished graph node into a small progress message for the UI."""
    update = update or {}
    if node == "extract":
        facts = {k: v for k, v in (update.get("profile") or {}).items() if v not in (None, [])}
        return {"type": "step", "step": "understood", "profile": facts,
                "query": update.get("query")}
    if node == "retrieve":
        return {"type": "step", "step": "searched", "pool_size": update.get("pool_size"),
                "checking": [s["name"] for s in (update.get("shortlist") or [])[:MAX_ASSESS]]}
    if node == "assess":
        return {"type": "step", "step": "assessed", "count": len(update.get("verdicts") or [])}
    return None


def chat_stream(message: str, session_id: str | None = None, is_reply: bool = False):
    """One turn, yielding progress events as each graph node finishes, then the result.
    The UI shows these live, so 20 seconds of work never looks like a frozen screen.

    is_reply: the message was built from tapped quick-reply options. Those are
    short ("75-90%", "Yes") and say nothing about the user's language, so keep
    replying in the language of the conversation."""
    global _graph
    if _graph is None:
        _graph = build()
    session_id = session_id or str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": session_id}}
    language = prompts.detect_language(message)
    if is_reply:
        language = _graph.get_state(cfg).values.get("language") or language
    # Reset this-turn fields so last turn's verdicts can't leak into this one.
    inputs = {"message": message, "language": language,
              "verdicts": [], "shortlist": [], "answer": "", "errors": [], "pool_size": None,
              "questions": [], "questions_intro": "", "focus_found": None}
    # Our own running copy of the state. The checkpointer saves in the background,
    # so reading it mid-stream can return the PREVIOUS step's state.
    live = {**_graph.get_state(cfg).values, **inputs}
    for chunk in _graph.stream(inputs, cfg, stream_mode="updates"):
        for node, update in chunk.items():
            live.update(update or {})
            event = _step_event(node, update)
            if event:
                yield event
            if node == "check_missing":
                # Tell the UI which branch we're taking, so it doesn't show
                # "filtering schemes" while we're actually asking a question.
                yield {"type": "step", "step": "route", "route": route(live)}

    out = live   # every field is plain overwrite, so this IS the final state
    questions = out.get("questions") or []
    said = out["answer"] + ("".join(f"\n- {q['question']}" for q in questions) if questions else "")
    history = (out.get("history") or []) + [{"role": "user", "content": message},
                                            {"role": "assistant", "content": said}]
    _graph.update_state(cfg, {"history": history[-12:]})
    yield {"type": "result", "session_id": session_id, "answer": out["answer"],
           "questions_intro": out.get("questions_intro") or "", "questions": questions,
           "profile": out.get("profile") or {}, "verdicts": out.get("verdicts") or [],
           "pool_size": out.get("pool_size"), "errors": out.get("errors") or []}


def chat(message: str, session_id: str | None = None, is_reply: bool = False) -> dict:
    """Same turn without streaming: returns just the final result."""
    result = {}
    for event in chat_stream(message, session_id, is_reply):
        result = event
    return result
