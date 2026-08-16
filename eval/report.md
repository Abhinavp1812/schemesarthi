# SchemeSarthi - evaluation report

Generated: 2026-08-16T09:21:12+00:00  
Catalogue: **4,221 schemes** with detail text, 59,647 recovered facet rows  
Eval set: 100 synthetic profiles, 500 labelled (profile, scheme) pairs

## How ground truth is obtained

myScheme's faceted search implies a structured eligibility classification for every
scheme. Inverting that search (asking "which schemes match `gender=Female`?" for every
facet value) recovers it per scheme - see `app/facets.py`. Ground truth therefore comes
from the portal's own classification.

The agent's eligibility node never sees a facet. It reads the same published eligibility
prose a citizen would read. So this measures whether the model's reading of the text
agrees with the government's own tagging - not whether it can echo an input.

## Eligibility accuracy

| Metric | Value |
|---|---|
| **Overall accuracy** | **62.6%** (500 pairs scored) |
| Hard negatives (person demonstrably ineligible) | 300 |
| **False-eligible rate** (told someone yes when the answer is no) | **0.7%** (2 cases) |
| Over-cautious rate (said no when nothing ruled them out) | 85.0% (170 cases) |
| Accuracy on negatives whose restriction is stated in the text | 96.1% (230) |
| Accuracy on negatives the text never mentions | 88.6% (70) |
| Unanswered / call failures | 0 / 0 |

**Read the two directions separately - they are not equally trustworthy, and they do not
cost a user the same thing.**

The negative side is the strong result and the one that matters. A hard negative is a
pair where the portal's own tagging says this person cannot apply, and the model, reading
only the prose, agrees ~91% of the time when the restriction is written down. It says
"eligible" to a demonstrably ineligible person 0.7% of the
time. Over-promising is the error that sends someone to a government office with the
wrong documents; under-promising costs one extra question.

The two rows splitting negatives by *text-discoverable* are the honest part of that. A
scheme can be tagged women-only in the portal's facets while its published text never
mentions gender. The model cannot infer what the document does not say, so those cases
measure the data's silence rather than the model's reasoning.

**The over-cautious rate (85.0%) is an upper bound, not a
measurement.** A "compatible" label means only that no recovered facet contradicts the
profile - it does not mean the scheme is genuinely applicable. The facets cannot express
"this grant is for coir workers" or "this is for one rare disease", so a randomly
sampled compatible scheme is frequently one a careful examiner *should* reject. An
unknown share of these 'over-cautious' calls are simply correct. Fixing it properly means
sampling positives that are topically plausible rather than merely non-contradicted,which is the next thing this harness needs.

### Hand-verified golden set

A second, independent check. Each case is decided by one specific sentence a human read
in the scheme's published text, and `tests/test_golden.py` asserts that sentence is still
present verbatim - so the set cannot silently drift as the portal is edited.

**11/14 correct (78.6%)**

### The same task on two different models

Both runs use the identical prompt and the identical eval set; only the model differs.

| | `ollama:qwen2.5:7b-instruct` | `ollama:qwen2.5:3b-instruct` |
|---|---|---|
| Overall accuracy | **62.6%** | 62.8% |
| False-eligible rate | **0.7%** | 19.0% |
| Golden set | **11/14** | 7/14 |
| Pairs scored | 500 | 497 |

The false-eligible row is the one that matters. Telling someone they qualify for
something they demonstrably do not is the error that costs them a wasted trip, and it is
the dimension on which the smaller model degrades first - which is exactly what makes the
eligibility node the interesting fine-tuning target rather than a solved problem.

### Accuracy by what decided the case

| Basis | n | Accuracy |
|---|---|---|
| `age-general` | 43 | 88.4% |
| `beneficiaryState` | 153 | 99.4% |
| `caste` | 30 | 86.7% |
| `disability` | 13 | 100.0% |
| `gender` | 23 | 91.3% |
| `isBpl` | 10 | 80.0% |
| `isGovEmployee` | 1 | 0.0% |
| `isStudent` | 20 | 90.0% |
| `minority` | 7 | 100.0% |
| `none` | 200 | 15.0% |

### Confusion

| Ground truth -> predicted | Count |
|---|---|
| compatible->eligible | 14 |
| compatible->needs_more_info | 16 |
| compatible->not_eligible | 170 |
| contradicted->eligible | 2 |
| contradicted->needs_more_info | 15 |
| contradicted->not_eligible | 283 |

## Retrieval - ablation (recall@10)

Each row removes one part of the stack, so the contribution of each is measured
rather than asserted.

| Configuration | recall@10 | Mean rank when found | Mean candidate pool | Median latency |
|---|---|---|---|---|
| dense only | 77.0% | 2.09 | 4,221 | 36 ms |
| BM25 only | 92.0% | 1.46 | 4,221 | 18 ms |
| hybrid, no pre-filter | 85.5% | 1.65 | 4,221 | 42 ms |
| full system | 96.0% | 1.4 | 315 | 81 ms |

The candidate-pool column is the point of the structured pre-filter: it cuts the search
space by roughly an order of magnitude before a single vector is compared, which is what
keeps a wrong-state scheme from being ranked at all.

Two caveats. Queries are built from each target scheme's own category and tags (see
`eval/dataset.py:query_for_target`), which favours BM25 - that is why lexical
search alone outscores hybrid-without-a-pre-filter here. And because the query is always
topically correct, this measures *ranking within 4,221 schemes*, not robustness to
paraphrase or to Hinglish. The dense leg earns its place on the queries this test does
not contain, which is a gap in the harness rather than evidence either way.

## Reproducing

```bash
python -m app.ingest.crawl --full     # data + recovered facets
python -m app.rag.index --rebuild     # embeddings
python -m eval.run_eval               # this report
```

Seed `20260815` fixes profile sampling, so the eval set is identical between runs
and a change in the numbers is a change in the system.
