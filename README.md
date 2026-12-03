---
title: SchemeSarthi
emoji: 🪔
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Which Indian govt schemes can you actually claim, and why
---

# SchemeSarthi

**Tell it who you are, in Hindi, English or Hinglish. It checks you against the official
eligibility rules of India's ~4,800 government welfare schemes and tells you, per scheme:
eligible, not eligible, or "need one more detail", quoting the government's own criteria.**

```
"I am a 62 year old widow in Bihar and need a pension"
  -> profile {age: 62, gender: Female, state: Bihar, marital_status: Widowed}
  -> 4,771 schemes -> SQL pre-filter -> 586 -> hybrid search -> top 6 checked one by one
  -> "maybe" on 6 schemes, asks: BPL card? already get a pension?

"haan BPL card hai, income 40 hazar, koi pension nahi milti"
  -> 3 schemes flip to ELIGIBLE with amounts (Rs 400/month, Rs 300/month), answered in Hinglish
```

---

## Results

Measured with `gpt-5-mini` on Azure, seeded, against ground truth recovered from the portal's
own facet classification (which the model never sees; it reads only the eligibility prose).

### Eligibility: 200 labelled (profile, scheme) pairs

| Metric | Result |
|---|---|
| **False-eligible rate, LLM alone** (said yes to a demonstrably ineligible person) | **0.0%** (0 of 119) |
| Correctly rejected when the text states the restriction | **92.2%** (77 cases) |
| Correctly rejected incl. cases where the text is silent | 71.4% |
| Facet-compatible pairs answered "not eligible" (over-caution, upper bound) | 11.2% |
| Facet-compatible pairs wrongly hidden by the pre-filter | 0.0% |

| Rejection basis | Correctly rejected (LLM alone) | Text actually states it |
|---|---|---|
| State | 100% | 24 of 24 |
| Caste | 95.8% | 19 of 24 |
| Gender | 87.0% | 21 of 23 |
| Age, too old | 45.8% | 7 of 24 |
| Age, too young | 29.2% | 6 of 24 |

Gender was 71.4% one run earlier: the examiner kept answering "needs more info" for a widowed
*man* against a widow pension ("we need to know if your husband..."). One line in the prompt -
*"widow / woman / girl / mother" mean Female; a widower is not a widow* - took it to 87%.

**Age is weak for the model, and the data says why:** in most schemes the age limit lives only
in the portal's facet, never in the text, so no reader of the text could know it. Age is
therefore enforced in **code**: strict SQL bounds plus a guard that refuses a confident
"eligible" near an age limit. The whole system (pre-filter + LLM) scores 0 of 119 false
"eligible" too, but that number is partly by construction (filter and ground truth share the
facets), so the honest headline is the LLM-alone one.

The metric that matters is false-eligible, not accuracy: "need one more detail" costs a citizen
a question; a wrong "yes" costs them a bus fare and a wasted day at an office.

### Retrieval: recall@10 over 100 schemes

Queries are written by an LLM told **not** to use the scheme's name, acronym or state, so this
tests paraphrase rather than name lookup.

| Configuration | recall@10 |
|---|---|
| Dense vectors only | 84% |
| BM25 only | 82% |
| Hybrid, no pre-filter | 88% |
| **Full system** (pre-filter + hybrid + RRF) | **98%** |

The pre-filter adds +10 points over hybrid alone while cutting the search space ~7x
(4,771 -> ~718 schemes). Queries are regenerated each run, so single configs move a few
points (dense: 74-84%); the full system has stayed at 96-98% across three runs.

Full report: [`eval/report.md`](eval/report.md). Re-run with `python -m eval.run_eval` (seeded, ~$1-2).

---

## The idea that makes this work

Asking an LLM to read 4,800 eligibility paragraphs and extract rules gives you 4,800 chances
to hallucinate a criterion. So this doesn't.

myscheme.gov.in has a **faceted search**: filter by state, gender, caste, age, occupation, BPL,
disability... The portal therefore already holds a structured eligibility classification for
every scheme. It just never shows it per scheme. **So invert the search**: for every value of
every facet, ask "which schemes match?" and record the answer.

```
GET /search/v6/schemes?q=[{"identifier":"gender","value":"Female"}]        -> 790 slugs
GET /search/v6/schemes?q=[{"identifier":"age-general","min":18,"max":18}]  -> 3,808 slugs
```

~107 facet values + a 21-point age grid = **48,871 eligibility tags across 4,771 schemes, with
zero LLM extraction.** That table is (1) a deterministic SQL pre-filter in front of search and
(2) free ground truth for evaluation.

Rule the pre-filter never breaks: **unknown never excludes.** If the user hasn't said whether
they're a student, student-only schemes stay in; the LLM then answers "needs more info" and
names the missing fact. Dropping a scheme early can never be undone; keeping a wrong one is cheap.

## Architecture

```
 user message (Hindi / English / Hinglish)
        │
   extract ──────── gpt-5-mini, minimal reasoning, Structured Outputs
        │           facts -> profile (merged across turns) + English search query
   check_missing ── a RULE, not a model: do we know state / age / gender?
        ├── ask_user   (2+ unknown, first 2 turns only, never the same question twice)
        ├── smalltalk
        └── retrieve
              │  1. SQL pre-filter over recovered facets     4,771 -> ~600
              │  2. BM25 (SQLite FTS5)  +  vectors (text-embedding-3-small, 512-d)
              │  3. Reciprocal Rank Fusion: score = Σ 1/(60 + rank)
           assess ─── ONE scheme per LLM call, 6 in parallel, low reasoning
              │       + code guards: no evidence -> no "eligible"; age-gap -> no "eligible"
           answer ─── in the user's language (detected by a rule), cites myscheme links
              │       + 1-3 follow-up questions with tap-to-answer options
              ▼
   user answers ──── same search re-run with the richer profile -> "maybe" flips to yes / no
```

### Follow-up questions: ask what decides the most schemes

Every "maybe" verdict names the facts it is missing ("class 12 marks", "BPL card"). The
answer step merges those across schemes and proposes questions; **code** then keeps only
questions that settle a real "maybe", drops anything already asked, ranks by how many schemes
each answer decides, and caps it at 3. Options line up with the schemes' cut-offs
("up to 1 lakh / 1-2.5 lakh / ..."), so one tap answers it.

```
"meri beti 19 saal ki hai, UP mein rehti hai, padhai ke liye scholarship chahiye"
  -> 6 maybes. Asks: what is she studying now? (4 schemes)  family income? (4)  category? (3)
taps: Undergraduate · 1-2.5 lakh · OBC
  -> 3 pre-matric (class 9-10) schemes drop to "not eligible"; PM-YASASVI (OBC, UG) appears
```

Answering is a `give_details` turn: the agent re-runs the **previous** search instead of
treating "1-2.5 lakh" as a new query, so the schemes the user just answered for get re-judged.

LangGraph state machine; sessions checkpointed per `session_id`. The UI streams each step
live over Server-Sent Events.

| Decision | Why |
|---|---|
| **SQLite for everything** (rows, facets, FTS5, vectors) | One 95 MB file. No server, nothing to keep in sync. |
| **No vector database** | 14,090 vectors x 512 dims = one matrix multiply, a few ms, and *exact*. ANN indexes save time we don't need to save. |
| **One scheme per eligibility call** | The original version measured 6-per-call at 64% correct rejection vs 100% at 1-per-call on the same cases. |
| **Evidence fields before `status` in the schema** | The model writes fields in order, so it must list criteria before committing to a verdict. |
| **Reply language decided by code** | Models don't reliably mirror the user's language; a script/keyword rule does. |
| **Reasoning effort per step** | `minimal` for extraction/questions/writing, `low` only for the eligibility judgement. Cut a turn from ~25s to ~15s. |

## Bugs the evaluation and testing caught

1. **The government moved the API.** The detail endpoint went from v5 to v6 with no notice;
   v5 now returns HTTP 500 for every scheme. v6 also serves text for 550 schemes v5 never had
   (coverage 88% -> 99.9%). This is why the weekly sync exists.
2. **A Bihar widow was shown a Ladakh pension.** Ladakh is missing from the portal's state
   facet, so "unknown never excludes" kept the scheme for everyone. Fix: fall back to the
   state named in the scheme's own record.
3. **16-year-olds told they qualified for adult schemes.** The stored age bound is an age where
   the portal said *no*, but the filter compared with `<=`. Most scheme texts never mention age,
   so the LLM couldn't catch it either. Fix: strict bounds in SQL, plus a code guard that
   refuses a confident "eligible" in the unsampled gap near an age limit.
4. **Answering the agent's question changed nothing.** "She is the only girl child" had no
   profile field to land in. Fix: an `other_facts` list the examiner treats as known.
5. **A college student was offered class 9-10 scholarships.** Nothing in the profile said
   *what* she studies, so pre-matric schemes stayed "maybe" forever. Fix: an `education_level`
   field, and "what are you studying now?" is the first question for students.
6. **Answering a follow-up re-searched from scratch.** "1-2.5 lakh" became the search query
   and the "maybe" schemes vanished unresolved. Fix: a `give_details` intent that re-runs
   the previous search.
7. **"Tell me about Sukanya Samriddhi" explained a different scheme.** It isn't on myScheme
   (it's a savings product); a loose keyword match pinned "Kisan Samriddhi Yojana". Fix: a
   named scheme must match every word of its name, else the answer says it isn't in the data.
8. **3 of 200 eval calls came back as refusals** (1 of 200 after the fix) ("I'm sorry, but I cannot assist...") on
   ordinary welfare questions, so they weren't JSON. A refusal is random, not a verdict:
   one retry, and if it still fails the scheme is shown as "maybe", never "eligible".
9. **The UI said "filtering schemes" while the agent was asking a question.** The checkpointer
   saves in the background, so reading it mid-stream returned the previous step's state.
   Fix: the stream keeps its own running copy of the state.
10. **PM-KISAN's "Rs 6,000 a year" appeared next to Kisan Vikas Patra** (a savings
    certificate). The answer step had matched benefits to schemes by number. Fix: match by
    exact name, and a code check that **every number shown must appear in that scheme's own
    benefit text**, else the amount is left out. The same check drops any sentence in the
    opening that quotes a number from nowhere.

## Running it

**Already set up?** Double-click `run.bat`. It starts the server and opens http://localhost:8000.

From scratch:

```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env                 # Azure endpoint + key + deployment names

python -m app.crawl                    # ~40 min, ~6k polite requests, max 4 req/s
python -m app.index                    # embeds ~14k chunks, ~$0.10
uvicorn main:app --port 8000           # http://localhost:8000
pytest -q                              # offline tests: no network, no key
```

Weekly sync: `python -m app.crawl --refresh` re-checks every scheme's text against a content
hash; only changed schemes lose their vectors, so `python -m app.index` re-embeds just those.

Hosting: the `Dockerfile` runs on any container host (port 7860). `scripts/deploy_space.py`
targets Hugging Face Spaces, but since late 2026 Docker Spaces need an HF PRO plan.

| Endpoint | |
|---|---|
| `GET /` | Chat UI (live pipeline, verdict cards, Hindi voice input) |
| `POST /chat/stream` | Server-Sent Events: progress per step, then the result |
| `POST /chat` | Same, as one JSON response |
| `GET /schemes/{slug}` | A scheme plus its recovered facets, so any verdict can be audited |
| `GET /health` | Counts and config |

Public-demo protection: 15 messages per IP per hour, 400 per day globally (each turn is ~8 LLM calls).

## Limitations

- **Advisory only.** Verdicts reflect criteria published on myScheme; departments decide.
- **Facet ground truth is the portal's classification, not the statute.** Where the portal is wrong, so is the eval.
- **No documents-required data.** The public API doesn't expose it, so nothing cites a document list.
- **Sessions live in memory.** A restart forgets conversations; `SqliteSaver` is a one-line swap.
- **Verdict cards are in English.** The examiner reasons in English (it is more accurate there);
  the reply, questions and options are in the user's language.
- **Names must match.** "Tell me about X" finds X only if every word of X is in a scheme's name;
  otherwise it says the scheme isn't in the data rather than guess.
- **Income caps, land size, course of study** aren't facets, so they're judged from text only.

## Layout

```
app/
  config.py     settings from .env           llm.py      the only file that calls the LLM
  myscheme.py   polite API client + pacer    clean.py    raw CMS JSON -> clean text
  crawl.py      4-pass ingest, resumable     db.py       SQLite schema, content hashing
  facets.py     facet inversion + pre-filter index.py    chunks, FTS5, embeddings
  search.py     pre-filter + BM25 + vectors + RRF
  prompts.py    every prompt, one file       agent.py    LangGraph agent + code guards
  ui.html       single page, no build step
main.py         FastAPI: SSE streaming, rate limits
eval/           run_eval.py -> report.md
tests/          offline unit tests
run.bat         double-click to run locally
```
