# SchemeSarthi

**Tell it who you are, in Hindi, English or Hinglish. It tells you which of India's ~4,800
government welfare schemes you can actually claim — and why.**

India runs thousands of welfare schemes across 36 states and 50+ ministries. Most people
eligible for them never claim them, because finding out requires knowing the scheme exists,
then reading its eligibility criteria, then deciding whether a sentence like *"the applicant
should belong below the poverty line"* applies to you. The information is public. It is just
unusable.

SchemeSarthi is a retrieval and reasoning system over that corpus. It asks a couple of
questions, then returns schemes with a per-scheme verdict — eligible, not eligible, or needs
more information — each one citing the government's own published criteria.

```
"meri beti 19 saal ki hai, UP mein rehti hai, college ke liye scholarship chahiye"

→ profile: {age: 19, gender: Female, state: Uttar Pradesh, is_student: true}
→ english query: "scholarship for girl student higher education Uttar Pradesh"
→ 4,221 schemes → structured pre-filter → hybrid search → 8 assessed
→ answer, in Hinglish, with per-scheme verdicts and links to myscheme.gov.in
```

---

## Results

### Eligibility judgement

Measured on **100 synthetic profiles / 500 labelled (profile, scheme) pairs**, judged by
`qwen2.5:7b-instruct` running locally on an RTX 5060. Ground truth comes from the portal's
own facet classification, which the model never sees — it reads only the published
eligibility prose. 0 call failures.

The interesting column is the one on the right, because these are before and after a round of
eval-driven fixes described below.

| Metric | Before | After |
|---|---|---|
| **False-eligible rate** — said yes when the answer is demonstrably no | 0.7% | **0.7%** (2 of 300) |
| Correctly rejected, restriction stated in the text | 91.2% | **96.1%** |
| Correctly rejected, all hard negatives | 90.3% | **94.3%** |
| Hand-verified golden set | 10/14 | **11/14** |
| Overall accuracy, both directions | 73.0% | **62.6%** |

**Overall accuracy went down, and that is the honest headline.** Every dimension that
measures "can this system tell when someone genuinely does not qualify" improved:

| Rejection basis | Before | After |
|---|---|---|
| Wrong state | 94.5% | **99.4%** |
| Student-only schemes | 53.3% | **90.0%** |
| Caste | 73.7% | **86.7%** |
| Minority | 71.4% | **100%** |
| Gender | 90.0% | **91.3%** |
| **Age limits** | **not tested at all** | **88.4%** |

What got worse is over-caution: the model now answers `not_eligible` for 85% of
facet-compatible pairs, up from 53%. That figure is an upper bound rather than a measurement
— a "compatible" label only means no recovered facet contradicts the profile, not that the
scheme is genuinely applicable, and a randomly sampled compatible scheme is frequently one a
careful examiner *should* reject. But the direction is real: the system trades usefulness for
caution. It errs by saying "I need more information" about schemes a person will never get,
rather than by promising them something they cannot have.

### How those fixes were found

Manual testing surfaced a 24-year-old being offered a scheme capped at 23. Two causes, and
neither was the one I expected:

1. **The eval was blind to it.** `HARD_FACETS` excluded age because it is grid-sampled and
   therefore approximate — sensible for ground-truth purity, except it meant 73% of negatives
   were wrong-state cases, the easy ones, and *zero* tested an age limit. A targeted probe put
   the real number at 55%.
2. **Batching was the dominant cause.** The eligibility node judged six schemes per call to
   save round-trips. Same prompt, same model, same cases, varying only batch size:

   | schemes per call | correctly rejected |
   |---|---|
   | 1 | **100%** |
   | 3 | 58% |
   | 6 | 64% |

   The model can do the task. It cannot do it six times inside one generation without the
   later judgements degrading into hedges. `app/agent/nodes.assess_one` now judges exactly one
   scheme per request, concurrently.

Prompt work, by contrast, saturated fast. Several variants all landed between 55% and 60%,
and repeated runs of a *single unchanged* config varied by five points — wider than most of
the differences being chased. That is written up in `app/agent/prompts.py` so the next person
does not repeat it. The remaining errors are hedges, not false approvals; getting past them
likely needs a deterministic numeric check (parse the stated range from the text, compare in
code) rather than a better paragraph.

Both probes are permanent: `python -m eval.probes age` and `python -m eval.probes batching`.

### Why the model tier is not an implementation detail

The same prompt and the same 500 pairs, judged by the 7B and then by the 3B. *(Both measured
on the pre-fix configuration, under identical conditions — the absolute numbers have since
moved, the comparison between them has not.)*

| | `qwen2.5:7b-instruct` | `qwen2.5:3b-instruct` |
|---|---|---|
| **False-eligible rate** | **0.7%** (2 of 300) | **19.0%** (57 of 300) |
| Overall accuracy | 73.0% | 62.8% |
| Hand-verified golden set | 10/14 | 7/14 |

Overall accuracy drops ten points, which looks survivable. The false-eligible rate rises
**27×** — the 3B tells nearly one in five demonstrably ineligible people that they qualify.
On the golden set it approved a 78-year-old for a scheme whose text says *"aged between 18
years (completed) and 70 years"*. That is the failure that actually costs a citizen
something, and averaged accuracy hides it completely, which is why the harness reports the
two directions separately.

### Retrieval — ablation over the same 100 profiles

| Configuration | recall@10 | Mean candidate pool |
|---|---|---|
| Dense vectors only | 77.0% | 4,221 |
| BM25 only | 92.0% | 4,221 |
| Hybrid, no structured pre-filter | 85.5% | 4,221 |
| **Full system** | **96.0%** | **315** |

The pre-filter is the difference: +10.5 points over hybrid alone, while cutting the search
space **13×** before a single vector is compared. Caveats on how these queries are built are
in the report — they favour BM25, and they do not test paraphrase robustness.

---

## The idea that makes this work

Ask an LLM to read 4,800 eligibility paragraphs and extract structured rules, and you get
4,800 chances to hallucinate a criterion that sends someone to a government office with the
wrong documents. It is also slow and expensive.

So this project doesn't do that.

myscheme.gov.in has a **faceted search**. You can filter schemes by state, gender, caste, age,
occupation, disability, BPL status and a dozen more. That means the portal already holds a
structured eligibility classification for every scheme — it just never exposes it per scheme.
It only lets you filter *by* it.

**So invert the search.** For every value of every facet, ask "which schemes match?" and record
the answer:

```python
GET /search/v6/schemes?q=[{"identifier":"gender","value":"Female"}]                → 790 slugs
GET /search/v6/schemes?q=[{"identifier":"caste","value":"Scheduled Tribe (ST)"}]   → 341 slugs
GET /search/v6/schemes?q=[{"identifier":"age-general","min":18,"max":18}]          → 3,808 slugs
```

165 facet values plus a 21-point age grid — about 1,500 requests, once — and you have recovered,
per scheme, the government's own structured eligibility tags. **59,647 facet rows across all
4,771 schemes, with zero LLM extraction and therefore zero hallucination.**

That recovered table does two jobs:

1. A **deterministic pre-filter** in front of vector search, cutting the search space before a
   single embedding is compared.
2. **Ground truth for evaluation** — which is what makes it possible to measure eligibility
   accuracy over hundreds of cases without hand-labelling for a month.

Recovering the age ranges validates the approach nicely. Sampling the age facet on a grid and
taking each scheme's observed span reproduces the published text exactly:

| Scheme | Recovered from facets | Published eligibility text |
|---|---|---|
| Pradhan Mantri Suraksha Bima Yojana | 18–70 | *"aged between 18 years (completed) and 70 years"* |
| Pradhan Mantri Jeevan Jyoti Bima Yojana | 18–50 | *"The age of the applicant must be between 18 to 50 Years."* |
| Atal Pension Yojana | 18–40 | *"The minimum age of joining APY is 18 years and maximum is 40 years."* |

3,926 of 4,223 schemes carry a detectable age restriction. The sampled counts jump from 1,220
schemes at age 16 to 3,808 at age 18 — the shape you would expect from a corpus of mostly
adult-only welfare programmes, which is a good sign the data is real rather than an artefact.

---

## Architecture

```mermaid
graph TD;
	__start__([Start]):::first
	extract_profile("extract_profile<br/><i>small model</i>")
	check_missing("check_missing<br/><i>no model — a rule</i>")
	ask_user("ask_user<br/><i>small model</i>")
	smalltalk(smalltalk)
	retrieve("retrieve<br/><i>SQL pre-filter → BM25 + vectors → RRF</i>")
	assess("assess<br/><i>large model</i>")
	compose_answer("compose_answer<br/><i>large model</i>")
	__end__([End]):::last
	__start__ --> extract_profile;
	extract_profile --> check_missing;
	check_missing -.->|"2+ key facts unknown"| ask_user;
	check_missing -.->|"enough to search"| retrieve;
	check_missing -.->|"greeting"| smalltalk;
	retrieve --> assess;
	assess --> compose_answer;
	ask_user --> __end__;
	compose_answer --> __end__;
	smalltalk --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

*(The node/edge structure is generated from the compiled graph — `python -c "from
app.agent.graph import render_mermaid; print(render_mermaid())"` — so it cannot drift.)*

### Retrieval runs in three stages

Plain vector RAG is the wrong tool for "what am I eligible for", and it fails in two specific
ways:

- **Eligibility is structural, not semantic.** "Widow pension, Bihar, age 65" embeds almost
  identically whether the scheme serves Bihar or Kerala, widows or orphans. Cosine similarity
  cannot express *must*.
- **Scheme names are near-duplicates at scale.** Hundreds of state scholarships share
  vocabulary, so dense search alone confidently returns the wrong state.

| Stage | What it does | Why |
|---|---|---|
| 1. Structured pre-filter | SQL over the recovered facet tables | A hard gate. Removes schemes the person cannot apply for at all. |
| 2. Hybrid search | bge-small-en-v1.5 vectors + SQLite FTS5 BM25 | Vectors catch the paraphrase; BM25 catches the exact scheme name or acronym someone typed. |
| 3. Reciprocal Rank Fusion | Merge the two rankings by rank, not score | Cosine distance and BM25 are not on comparable scales. RRF needs only the ordering. |

The pre-filter is deliberately **recall-oriented**. Where facet data is coarse (age is sampled
on a grid, so an observed 18–70 is stored as a conservative 16–75) or missing entirely, the
scheme stays in the pool and the LLM reads the real eligibility paragraph. Losing a scheme here
is unrecoverable; passing a spurious one downstream is cheap — the eligibility node rejects it.

The same principle drives an easily-missed decision: **an unknown profile field never excludes a
scheme.** Roughly 900 of 4,800 schemes are flagged student-only, BPL-only or disability-only.
Treating "hasn't mentioned it" as "no" would strip all of them from someone who simply hadn't
said yet — so unknown keeps the scheme, and the model returns `needs_more_info` naming the
missing fact.

### Which steps get which model

| Step | Model | Reasoning |
|---|---|---|
| `extract_profile` + query rewriting | `qwen2.5:7b-instruct` | Turning *"60 saal ka hoon"* into `age=60` is mechanical, and on the critical path of every turn. |
| `check_missing` | **none** | Deciding whether we know enough is a rule. Rules should not cost a round-trip or be able to hallucinate. |
| `assess_eligibility` | `qwen2.5:7b-instruct` | Judging a person against a paragraph of criteria is the actual hard problem. |
| `compose_answer` | `qwen2.5:7b-instruct` | Has to match the user's language and cite accurately. |

**One model, not two — and that is the measured answer, not the obvious one.** The design
started with the standard split: a cheap small model for the mechanical steps, a big one for
reasoning. Two things killed it. The 3B was 27× worse on false-eligible rate (table above)
and dropped `state` during extraction, the single field that gates 4,000 of 4,200 schemes.
And on an 8 GB card a 7B (~5.5 GB with context) and a 3B (~2.3 GB) do not comfortably
co-reside, so alternating tiers every turn made Ollama evict and reload — tens of seconds per
swap, which is *slower* than just keeping the better model resident. The tier split stays in
the code because it still expresses intent and is what the eval harness varies; both tiers
just point at the same model.

The model runs **locally through Ollama** on an 8 GB GPU. That is not a cost-saving
compromise, it is what makes the evaluation possible: a 500-pair sweep is ~270k tokens, and
every hosted free tier caps out well below that in a day. Locally the same sweep takes eight
minutes and can be re-run after every prompt change, which is the only way eval-driven
iteration actually works. `app/llm.py` still speaks to Groq and Gemini — set
`LLM_PROVIDERS=ollama,groq,gemini` and they become fallback legs — but nothing depends on
them.

Running locally also *removed* a whole class of bug. Ollama constrains generation to the
JSON schema during decoding, so malformed structured output is impossible. Against Groq's
tool calling it was merely unlikely, and `tool_use_failed` happened often enough that
`app/llm.py` carries a salvage path for it (the model's output is correct and sits inside
the 400 response; parsing it back out recovers the turn).

Extraction and query rewriting share **one** call — same context, same understanding of the
message — so splitting them would double latency to buy nothing.

---

## Evaluation

Two independent measurements, because they can fail differently.

### 1. Facet-grounded eligibility accuracy

```
ground truth  ←  the portal's structured facets     (what the government says)
prediction    ←  the LLM reading eligibility prose  (what the agent decides)
```

The eligibility node **never sees a facet**. It sees the same paragraph a citizen would read. So
"did the model conclude what the portal's own classification says?" is a real question, not a
tautology.

Two details keep it honest:

- **A `compatible` label only means "not ruled out."** The facets do not encode income caps, so
  both `eligible` and `needs_more_info` are accepted for those; only the hard negatives demand
  an exact `not_eligible`.
- **A scheme can be tagged women-only while its text never mentions gender.** The model cannot
  infer what the document does not say, so negatives are split into *text-discoverable* and
  *not*, and both are reported. The text-discoverable number reflects the system's real
  capability; the other measures the data's silence.

The headline metric is not overall accuracy but the **false-eligible rate**. Under-promising
costs a user one extra question. Over-promising costs them a bus fare and a wasted afternoon.

### 2. Hand-verified golden set

A small set where each case is decided by one specific sentence a human read in the scheme's
published text. `tests/test_golden.py` asserts every quote is still present **verbatim** in the
crawled data — so if the government rewrites a criterion, the case fails loudly instead of
quietly grading against text that no longer exists.

### Retrieval is reported as an ablation

Each configuration removes one part of the stack, so the contribution of the pre-filter and of
each search method is measured rather than asserted. See [`eval/report.md`](eval/report.md).

```bash
python -m eval.run_eval                 # regenerates the report
python -m eval.run_eval --profiles 25   # quick pass while iterating on prompts
```

Profile sampling is seeded, so the eval set is identical between runs and a change in the
numbers is a change in the system.

---

## The data pipeline

```bash
python -m app.ingest.crawl --full     # catalogue → details → facets → age grid
python -m app.rag.index --rebuild     # chunk → embed locally → vector store
```

**SQLite is the source of truth; the vector index is derived and disposable.** Everything needed
to rebuild it lives in the `schemes` table, which is what lets the weekly sync re-embed a handful
of changed schemes instead of all 4,800.

Change detection is a `content_hash` over the fields a citizen would care about — deliberately
excluding `fetched_at` and list ordering, so a re-crawl returning identical content does no
embedding work at all. A [weekly GitHub Action](.github/workflows/sync.yml) re-crawls, re-embeds
only what moved, and writes `added / updated / retired / failed` to the job summary. `/health`
exposes the last sync report.

Schemes that disappear are **retired, not deleted** — and a retired scheme that comes back is
revived, which needed care: a hash-only check would short-circuit on unchanged content and leave
it invisible forever.

### Three engineering notes worth the space

**Getting rate-limited properly.** The first crawler used a semaphore and a fixed per-worker
sleep. It burst to ~30 req/s and the portal 429'd **3,062 of 4,749** requests, then temporarily
blocked us. Two things were wrong: pacing was per-worker, so N workers each sleeping `delay`
produced N× the intended rate; and every worker reacted to its own 429 independently, so a
server asking everyone to slow down got hit by all the other workers anyway. The replacement is
a global send schedule plus a single gate that every worker waits on, honouring `Retry-After`,
widening the interval multiplicatively and decaying it back on sustained success. Re-run at
4 req/s: **3,221 requests, 0 failures, 0 backoffs.** The regression tests in
`tests/test_limiter.py` are one per bug.

**Dropping the vector database.** This ran on Chroma first. At 13,673 chunks its persisted HNSW
index failed to load in a second process after a clean write, and after rebuilding the segment,
queries failed again with a different internal error — two corruptions of an index whose
underlying data was intact. The replacement is ~130 lines: vectors live in the same SQLite file,
and because they are L2-normalised, cosine similarity over the whole catalogue is one
matrix-vector product — **a few milliseconds, exhaustively**. ANN indexes exist to avoid an O(n)
scan; at n = 13,673 that scan is already cheaper than the machinery avoiding it. Losing the
dependency also made results *exact*, which matters for evaluation: an approximate index makes
scores depend on graph-construction order, so a re-run can move a number with nothing having
changed. At a few million vectors this decision flips back.

**A silent failure worth catching.** The age facet accepts
`{"identifier":"age-general","value":"25"}` without complaint — and ignores it, returning the
same 4,226 schemes for every age. The crawl looked perfectly healthy and produced a table in
which *no scheme had any age restriction*. Range facets need top-level `min`/`max`. The crawler
now asserts that different sampled ages return different result sets and refuses to write the
data otherwise.

---

## Running it

```bash
git clone <this repo> && cd schemesarthi
python -m venv venv && venv\Scripts\activate      # Windows; use venv/bin/activate elsewhere
pip install -r requirements.txt

# Local inference - no API key needed anywhere in this project
# install Ollama from ollama.com, then:
ollama pull qwen2.5:7b-instruct       # reasoning tier
ollama pull qwen2.5:3b-instruct       # extraction tier
cp .env.example .env                  # defaults are already correct

python -m app.ingest.crawl --full     # ~25 min, ~6.5k polite requests
python -m app.rag.index --rebuild     # ~16 min on CPU, no API calls
uvicorn main:app --reload             # http://localhost:8000
```

Both models fit an 8 GB GPU (tested on an RTX 5060). For a faster first look, `--limit 200`
on the crawl gets you a working system in a couple of minutes.

| Endpoint | Purpose |
|---|---|
| `GET /` | Chat UI |
| `POST /ask` | Stateless question, optional structured profile |
| `POST /chat` | Multi-turn; the agent may ask before answering |
| `GET /schemes/{slug}` | One scheme **plus its recovered facets** — a verdict you can audit |
| `GET /health` | Index counts, dependency checks, last sync report |
| `GET /docs` | OpenAPI |

```bash
pytest tests -q     # offline: no network, no LLM key, no crawled data needed
```

**Cost: ₹0, and no API key at all.** Inference runs on a local GPU, embeddings on the CPU,
storage is one SQLite file, GitHub Actions and Hugging Face Spaces are free. Hosted providers
remain wired up as optional fallback, and the rate-limit handling built for them is still
here — that work is described below, because getting throttled by a government API is the
part of this project that taught the most.

### Deploying

[`Dockerfile`](Dockerfile) targets Hugging Face Spaces (Docker SDK, port 7860). The embedding
model is baked into the image so the first request doesn't pay a download, and
`docker-entrypoint.sh` either uses a mounted `data/` directory or bootstraps the crawl on first
boot. *Not currently deployed to a public URL — the image builds and runs locally, but I have not
pushed it to a Space.*

---

## Layout

```
app/
  config.py            all tuning in one place, sourced from .env
  models.py            Pydantic contracts shared by every layer
  facets.py            the recovered-eligibility layer + profile → SQL pre-filter
  db.py                SQLite: source of truth, content hashing, FTS5, vectors
  llm.py               provider abstraction: retry, cross-provider fallback, tiers
  ingest/              adaptive-rate crawler, normalizer, 4-pass pipeline
  rag/                 chunking, local embeddings, vector store, hybrid retrieval
  agent/               LangGraph state machine, nodes, prompts
  api.py               FastAPI
  ui/index.html        single-page chat, no build step
eval/                  dataset construction, harness, golden set, targeted probes, report
tests/                 188 offline tests
docs/                  the API reverse-engineering notes this was built from
```

---

## Limitations

- **Eligibility is advisory.** Verdicts reflect criteria published on myScheme. Departments make
  the actual decision, and every answer says so.
- **550 of 4,771 schemes have no detail document upstream** — the portal lists them in search but
  serves `data: null`. They stay searchable by name and description; they cannot be assessed.
- **No documents-required data.** The public API doesn't expose it and the portal's own tab is
  served by an authenticated endpoint. Left null rather than inferred, so nothing cites a
  document list that was never seen.
- **Facet ground truth is the portal's classification, not the statute.** Where the portal is
  wrong, the eval inherits that.
- **Sessions are in-process** (`MemorySaver`). A restart forgets them; swapping to a SQLite
  checkpointer is a one-line change, which is why graph state is kept strictly JSON-native.
- **Hinglish handling is prompt-based**, not fine-tuned — see below.
- **The over-caution number is an upper bound**, not a measurement. See
  [`eval/report.md`](eval/report.md); fixing it means sampling eval positives that are
  topically plausible, not merely non-contradicted, and that is the next thing the harness
  needs.
- **A 7B model is not a 70B, and prompt work has saturated.** The residual errors are hedges:
  `needs_more_info` where the text stated a limit plainly enough to say no. Several prompt
  variants all landed within a 5-point band that is itself the run-to-run noise. The next real
  gain is a deterministic numeric check — parse the stated range out of the text and compare
  in code — or a stronger model, not more prompt engineering.
- **Over-caution is the current failure mode.** 85% of facet-compatible pairs come back
  `not_eligible`. Part of that is the metric (a compatible scheme is often genuinely
  inapplicable), part is real. It errs safe, but it errs.

## Next

The extraction step is the obvious fine-tuning target, and running locally makes the whole
loop tractable: train it, `ollama create` it, and re-run the same 500-pair harness against it
in eight minutes.

The case is already measurable. On the same eval set the 3B extraction model drops fields the
7B catches — a message naming both an occupation and a state came back with the occupation and
no state, which silently widens the pre-filter. That is a narrow, mechanical failure on a task
with abundant training data: the system generates Hinglish message → structured profile pairs
as a by-product of running. The benchmark that matters is base 3B vs fine-tuned 3B vs 7B on
extraction F1, latency, and VRAM — and the interesting outcome is either direction.
