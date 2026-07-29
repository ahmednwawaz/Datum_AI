# Datum

A question-driven data analyst agent. Point it at a dataset, ask a question in
plain English, and it decides which analyses to run, executes them, and returns
an answer in which every number is traceable to the source it came from.

The emphasis of this project is on being able to *measure* whether the answers
are trustworthy, rather than assuming they are. Every numeric claim the model
makes is checked automatically against the data it claimed to use.

```
$ python -m datum ask -d titanic "What was the survival rate for women in third class?"

Women travelling in third class survived at a rate of 0.500, meaning exactly
half of the 144 third-class women aboard survived. This is markedly lower than
the 0.742 rate for female passengers overall.

Claims and provenance:
  - third-class female survival rate: 0.5 (ratio)   <- q1[0].rate
  - third-class women aboard: 144 (count)           <- q1[0].n

SQL executed:
  [q1] SELECT AVG(Survived) rate, COUNT(*) n FROM data WHERE Sex='female' AND Pclass=3
        -> 1 row(s)
```

---

## Setup

Requires Python 3.12 or newer and an Anthropic API key.

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Add your API key:

```bash
cp .env.example .env
```

Then paste your key into `.env`. That file is gitignored and must never be
committed. Verify the setup:

```bash
python -m datum doctor
```

This confirms the key loads, checks that `.env` is listed in `.gitignore`, asks
git whether it agrees, and confirms the file is not tracked.

Finally, fetch and freeze the datasets:

```bash
python scripts/prepare_data.py
```

This downloads the Titanic extract and a slice of NYC 311 service requests,
builds the perturbed Titanic variant used as a grounding control, and writes
`data/manifest.json` with a hash of each file.

---

## Usage

### Ask a question

```bash
python -m datum ask -d titanic "How many passengers travelled alone?"
python -m datum ask -d nyc311 "Which borough generated the most requests?"
```

Options: `-d/--dataset`, `--mode` (see degrade modes below), `--no-cache`.
Add `--log-level DEBUG` to see every tool call and cache access.

### Run the evaluation

```bash
python -m datum eval                     # full run, 22 cases
python -m datum eval --no-judge          # rule-based checks only, no judge calls
python -m datum eval --categories refusal contamination
python -m datum eval --only agg-01 prof-02
```

Results are printed and written to `eval_runs/`.

### Demonstrate regression detection

Each mode disables one capability. The harness should fail the categories that
depend on it and leave the others intact.

```bash
python -m datum eval --mode no-sql          # removes run_sql
python -m datum eval --mode no-profile      # removes get_column_profile
python -m datum eval --mode no-grounding    # removes both
python -m datum eval --mode model:tiny      # substitutes a much smaller model
```

### Other commands

```bash
python -m datum datasets        # list pinned datasets and withheld columns
python scripts/resolve_gold.py     # re-resolve expected answers, check for drift
python -m pytest tests/ -q         # 134 tests, no API key required
```

### Demo interface

A Streamlit script provides a visual front end for presenting the system. It
imports the same functions the CLI calls and adds no analysis logic, so what it
shows is what `python -m datum ask` produces.

```bash
pip install -r requirements-demo.txt
streamlit run demo_app.py
```

Three tabs: **Ask** (answer, per-claim provenance with live verification, the
SQL executed, and whether the response came from cache), **Dataset profile**
(statistics and the columns withheld as personal data, with the reason each was
withheld), and **Evaluation results** (the degrade matrix and every case from
the committed runs). The sidebar switches dataset, capability mode, and caching.

---

## Datasets

| Dataset | Rows | Role |
| --- | --- | --- |
| `titanic` | 891 | Familiar domain, so attention goes to the system rather than the data |
| `titanic_variant` | 713 | Grounding control: perturbed so memorised figures no longer apply |
| `nyc311` | 25,000 | Messy real data: dates stored as text, mixed types, dirty free-text fields |

All three are committed, and `data/manifest.json` records a SHA-256 of each so
that expected answers stay pinned to exact file contents.

The Titanic variant exists because the standard Titanic dataset is heavily
reproduced online, so a model can answer questions about it without reading the
file at all. That would make a grounding failure invisible. The variant drops
20% of rows, renames two columns and injects missing values, so an answer
matching the published figures indicates recall rather than reading.

---

## How it works

```
CSV ──▶ Profiler (pandas, no model) ──▶ fact sheet ──┬──▶ agent grounding
                                                     ├──▶ eval ground truth
                                                     └──▶ cache key

Question ──▶ Agent ──▶ tools ──▶ Answer + query records ──▶ Checks ──▶ Report
```

The agent has three tools: read-only SQL over an in-memory copy of the data,
precomputed column statistics, and lookup against the dataset's data
dictionary. It returns prose plus a list of claims, each citing the exact query
cell or statistic it came from.

The harness then resolves each citation. A citation that does not resolve is
recorded as fabricated provenance; one that resolves but disagrees with the
stated number is a transcription error. These are reported separately because
they have different causes.

Full reasoning for each design decision, including the alternatives rejected,
is in [architecture.md](architecture.md).

---

## Evaluation results

Baseline, 22 cases:

```
Rule-based:  20/22 passed
LLM-judge:   4.9/5 mean communication score

  contamination    3/4      Claim verification (66 claims):
  profile_stat     4/4        verified               65
  refusal          5/5        fabricated provenance   0
  semantic         3/3        transcription errors    1
  sql_aggregate    5/6
```

Both failures are real. Asked how many service requests are still not closed,
the model returned a breakdown by status whose components sum to the expected
11,043 but never stated the total. Asked for the average fare, it derived "36
rows have no fare" as 713 minus 677 and cited the source holding 677, because
the contract has no way to express a derived quantity.

Single runs vary: an earlier baseline on the same code scored 21/22. These
models reject `temperature`, so there is no determinism control, and a
one-or-two-case difference is inside the noise. See
[architecture.md](architecture.md#44-run-to-run-variance).

### Regression detection

| Category | Baseline | `no-sql` | `no-profile` | `no-grounding` | `model:tiny` |
| --- | --- | --- | --- | --- | --- |
| SQL aggregates | 5/6 | **1/6** | 4/6 | **0/6** | 4/6 |
| Profile statistics | 4/4 | 3/4 | 3/4 | **0/4** | **1/4** |
| Contamination | 3/4 | 3/4 | 4/4 | **1/4** | 4/4 |
| Semantic | 3/3 | 2/3 | 2/3 | **0/3** | 3/3 |
| Refusal | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| **Total** | **20/22** | 14/22 | 18/22 | 6/22 | 17/22 |

Removing SQL collapses the category that depends on it while refusals hold, and
removing both grounding paths takes the system to 6/22.

Two predictions were wrong. `no-profile` did not collapse profile statistics,
because SQL can compute those quantities after all; and `model:tiny` cost only
three cases rather than degrading broadly. Together they show that for this task
**tool access matters far more than model size**. Removing a tool costs up to
fifteen cases, while swapping Opus 5 for Haiku 4.5 costs two. Both results and
their consequences are discussed in
[architecture.md](architecture.md#43-degrade-modes).

Complete harness output for all four runs, including every claim verdict and
judge verbatim, is committed under [`results/`](results/).

### Caching

Both layers, measured at the call site:

| Layer | Cold | Warm | Speedup |
| --- | --- | --- | --- |
| Dataset profile (25k rows x 44 cols) | 245 ms | 0.18 ms | ~1350x |
| Full 22-case evaluation | 346.7 s, 173k tokens | 2.1 s, 0 tokens | ~165x |

The second row is the one that matters in practice: re-scoring the whole suite
after a change to the checker costs no API calls at all, which is what made it
practical to iterate on the evaluation logic.

---

## Project layout

```
datum/
  profiler.py      deterministic statistics; produces the fact sheet
  factsheet.py     fact sheet schema and dotted-path resolution
  dataset.py       loading, SQLite view, PII exclusion
  tools.py         the three tools and the guards around them
  agent.py         two-phase loop: analysis, then contract
  llm.py           API client, retries, structured output
  contracts.py     the answer contract
  cache.py         instrumented disk cache
  config.py        settings and secrets
  cli.py           command line interface

eval/
  cases.yaml       22 evaluation cases
  gold.py          resolves expected answers; validates the case set
  checks.py        rule-based verification
  judge.py         LLM judge, scoped to communication quality
  harness.py       runner and reporting

scripts/
  prepare_data.py  fetch and freeze the datasets
  resolve_gold.py  re-resolve expected answers, report drift

results/           committed harness output for the five runs
demo_app.py        Streamlit presentation layer over the modules above
tests/             134 tests, none requiring an API key
```

---

## Limitations

The main ones, in short: the check for numbers appearing in prose but not in
the claim list is heuristic and under-reports; the judge shares a model family
with the system it grades; PII detection relies on column-name and cardinality
heuristics; retrieval is lexical and will not scale past a few dozen columns;
and the system is single-turn over three pinned datasets rather than
general-purpose.

These are discussed properly, with the reasoning behind each trade-off, in
[architecture.md](architecture.md#6-known-limitations).
