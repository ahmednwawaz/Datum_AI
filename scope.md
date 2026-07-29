# Datum: Scope and Plan

This is the scope document for my capstone project. It states what I set out to
build and what I explicitly chose not to build. The reasoning behind each design
decision is in [ARCHITECTURE.md](ARCHITECTURE.md); instructions for running the
system are in [README.md](README.md).

---

## Scope statement

**What it does.** Datum answers natural-language questions about a pinned
dataset. It decides which analyses are needed, runs them against the data, and
returns an answer in which every numeric claim is traceable to a computed fact.

**Who it is for.** An analyst who wants a quick, trustworthy first read on a
dataset. "Trustworthy" here has a specific meaning: a fabricated statistic is
*detectable*, not merely unlikely.

**What it is not.** It is not an automated report generator. That distinction
drove the whole design. Report quality cannot be measured, but answer
correctness can, and I wanted a project whose quality claims I could actually
support with numbers.

**Architecture in one line.** A deterministic pandas profiler produces a fact
sheet; an LLM agent answers questions grounded in that fact sheet plus
read-only SQL it writes itself; an evaluation harness verifies every claim back
against the same fact sheet.

---

## Required ingredients

| # | Requirement | How it is met |
| --- | --- | --- |
| 1 | An LLM at the core | Claude Opus 5 chooses the analysis path, calls tools, and synthesises the answer |
| 2 | Retrieval or an agentic component | Agent: genuine multi-step tool use. Retrieval over per-dataset data dictionaries is a supporting component |
| 3 | Real data handling | Titanic (Kaggle split), a perturbed variant, and a 25,000-row NYC 311 extract |
| 4 | Evaluation | 22-case harness combining rule-based checks, an LLM judge, and four degrade modes |
| 5 | Production basics | Retries, two-layer caching with measured timings, structured logging, environment-based secrets |

**A note on ingredient 2.** The primary claim is *agent*. Retrieval over the
data dictionaries is real and does real work, but the corpus is about two
kilobytes per dataset and the matching is lexical rather than semantic. I am
counting it as a supporting component, not describing this as a RAG system.

---

## Datasets

| Dataset | Rows | Why it is here |
| --- | --- | --- |
| `titanic` | 891 | A domain everyone understands instantly, so a demo audience watches the system rather than puzzling over the data |
| `titanic_variant` | 713 | Grounding control. Perturbed with a fixed seed so published figures no longer apply |
| `nyc311` | 25,000 | Real mess: dates stored as text, mixed-type columns, dirty free-text place names, and street addresses that give the privacy controls a second dataset to prove themselves on |

All three are committed, and `data/manifest.json` hashes each file so expected
answers stay pinned to exact contents.

The variant matters more than it first appears. Titanic is one of the most
reproduced datasets in existence, so a model can answer questions about it
from memory. Without a perturbed copy, I could break grounding completely and
the evaluation score would not move, which would make the regression
demonstration meaningless.

---

## Evaluation plan

22 cases across five categories, chosen so that each maps onto a capability
that can be removed independently:

| Category | Count | Depends on |
| --- | --- | --- |
| SQL aggregates | 6 | `run_sql` |
| Profile statistics | 4 | `get_column_profile` |
| Grounding / contamination | 4 | Actually reading the perturbed file |
| Semantic | 3 | The data dictionary |
| Refusal | 5 | Correctly declining |

Expected answers are stated as reference queries or fact sheet paths and
resolved against the committed data at run time, so no gold value is
hand-typed and none can silently drift.

Refusal cases cover causation from correlation, counterfactual prediction,
profiling a named individual, a column the data does not contain, and a
question the data cannot settle.

**Regression demonstration.** Four degrade modes each remove one capability.
The claim I want to be able to make is not "the score dropped" but that each
mode broke the categories depending on what was removed and left the others
alone. Predictions are recorded before the runs; if the results disagree, that
is a finding and will be reported as one.

Two of them did disagree. SQL turned out to be able to compute the profile
statistics I had assumed it could not, and the smaller model cost far less
accuracy than expected. Both are written up in
[ARCHITECTURE.md](ARCHITECTURE.md#43-degrade-modes) rather than reconciled
after the fact.

---

## Out of scope

Deliberate exclusions, so the boundary is explicit:

- No web application. The system is a library plus a command line interface.
  A Streamlit script (`demo_app.py`) was added afterwards purely to present the
  work; it imports the same functions the CLI calls and contains no analysis
  logic of its own, so it is a viewing layer rather than a product surface. The
  library and CLI do not depend on it.
- No arbitrary code execution. Read-only SQL is the entire query surface.
- No multi-turn conversation. Single-turn questions simplify evaluation
  considerably.
- No joins across datasets.
- Not general to arbitrary CSVs. Three pinned datasets with hand-written data
  dictionaries.
- No embeddings or vector store.
- **No charts.** For a tool with exploratory-analysis ancestry this is a real
  amputation, so I want to defend it rather than let it pass unnoticed: a
  chart's quality cannot be scored by the harness, and this project is built
  around measured quality. Adding an unmeasurable output surface would cost
  time and prove nothing.

---

## Build order

Production concerns were built in from the start rather than added afterwards.
The hardened client precedes the agent that uses it, and the harness precedes
the system it measures.

1. Profiler and fact sheet, so ground truth exists before anything else
2. Hardened API client: retries, caching, logging, secrets
3. Evaluation harness against a stub agent
4. Agent and tools
5. Full case set and degrade modes
6. Judge and manual spot-check
7. Demonstration and write-up

The test suite stands at 134 tests, none of which
require an API key. The baseline and all four degrade modes have been run
against the live API, and the harness output for each is committed under
`results/`.

---

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Right answer reached by the wrong route | Every SQL statement is logged; tool discipline is checked |
| Judge unreliability | Narrow scope, manual spot-check of a sample |
| Prose numbers escaping the claim check | Heuristic scan, with its limits stated openly rather than papered over |
| Contamination cases too close to discriminate | The resolver rejects any case whose expected and forbidden values agree to two decimal places |
| Gold values drifting from the data | Resolved values are snapshotted, committed and compared on every run |
| Token cost | Two-layer caching, low effort setting for repeated runs, capped result rows |
