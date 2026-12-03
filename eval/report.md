# SchemeSarthi (rebuild) - evaluation report

Generated 2026-12-03 14:45. Seed 7. Model: gpt-5-mini (Azure), eligibility judged one scheme per call at low reasoning effort.

## 1. Retrieval: recall@10

100 schemes. The query is written by an LLM told NOT to use the scheme's name, acronym or state, so this tests paraphrase, not name lookup.

| Configuration | recall@10 |
|---|---|
| dense only | 84.0% |
| BM25 only | 82.0% |
| hybrid, no pre-filter | 88.0% |
| full system | **98.0%** |

Mean candidate pool after the pre-filter: **718** of 4,771 schemes (7x smaller search space).

## 2. Eligibility

200 labelled (profile, scheme) pairs, 1 call errors, 148s wall clock.

Two views. **Whole system** = SQL pre-filter + LLM, i.e. what a user sees. **LLM alone** = the examiner reading only the eligibility text, which is the safety net for schemes whose facet data is missing.

| Metric | Value |
|---|---|
| **False-eligible rate, whole system** (told a demonstrably ineligible person yes) | **0.0%** (0 of 119) |
| False-eligible rate, LLM alone | 0.0% (0 of 119) |
| LLM alone: correctly rejected, restriction stated in the text (77 cases) | 92.2% |
| LLM alone: correctly rejected, all hard negatives (incl. text silent) | 71.4% |
| Facet-compatible pairs answered not_eligible (over-caution, upper bound) | 11.2% |
| Facet-compatible pairs wrongly hidden by the pre-filter | 0.0% |

| Rejection basis | Cases | Text states it | LLM: correctly rejected | LLM: false eligible | System: false eligible |
|---|---|---|---|---|---|
| age_high | 24 | 7 | 45.8% | 0.0% | 0.0% |
| age_low | 24 | 6 | 29.2% | 0.0% | 0.0% |
| caste | 24 | 19 | 95.8% | 0.0% | 0.0% |
| gender | 23 | 21 | 87.0% | 0.0% | 0.0% |
| state | 24 | 24 | 100.0% | 0.0% | 0.0% |

Age is the weak spot for the LLM alone, and the reason is in the data: most scheme texts never mention an age limit. The portal's age facet does, which is why age is enforced in code (strict SQL bounds + a deterministic guard in `agent.judge`) rather than left to the model.

## Caveats

- Ground truth is the portal's facet classification, not the statute. Where the portal is wrong, the eval inherits it.
- A *compatible* pair only means no facet contradicts the profile. Facets don't encode income, land or documents, so many compatible pairs are genuinely not eligible; the over-caution number is an upper bound.
- Age negatives use the widened age window from Phase 3, so the test age is past the true limit by construction.
- Queries are LLM-written. Real citizens are messier; this is a floor on difficulty, not a ceiling.
