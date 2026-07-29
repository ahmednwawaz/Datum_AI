# Datum: Project Brief

What I built, the reasoning behind each significant design decision, what the
evaluation measured, and where I would take it next.

Companion documents: `architecture.md` (full decision record and alternatives),
`README.md` (setup and usage), `results/` (raw harness output for all five runs).

---

## 1. Summary

Datum is a question-driven data analyst agent. It takes a natural-language
question about a pinned dataset, decides which analyses are required, executes
them through tools, and returns prose plus a structured list of claims. Each
claim carries a machine-resolvable pointer to the exact query cell or precomputed
statistic it came from, and an evaluation harness resolves every pointer and
compares values.

The design constraint I set was that **hallucinated figures should be
detectable, not merely unlikely**. Everything else follows from that.

Roughly 2,000 lines of Python, a 22-case eval harness, 134 tests, three pinned
datasets, and a Streamlit layer for demonstration.

**Baseline: 20/22 cases pass, 65/66 claims resolve and match their cited
sources, 0 fabricated provenance, judge mean 4.9/5.**

Stack: Claude Opus 5 (agent), Haiku 4.5 (degrade target), Sonnet 5 (judge),
pandas, SQLite, pydantic, diskcache.

---

## 2. Why this shape

The obvious build is auto-EDA: ingest a CSV, emit charts and a written summary.
I rejected it for three reasons that all reduce to the same problem.

*It is unevaluable.* There is no gold answer for "is this a good summary", so
rule-based checks degenerate into keyword matching and an LLM judge ends up
carrying the entire harness.

*The LLM becomes a garnish.* In a report generator, pandas does the analysis and
the model writes prose over the top. Hard to argue an LLM is at the core when it
could be deleted and replaced with a template.

*A fixed pipeline is not an agent.* "Run these eight analyses in order" is
deterministic control flow, not tool-use with a decision in it.

Making it question-driven fixes all three at once: the model chooses the
analysis path, every answer has a checkable value, and refusals become a natural
category rather than an invented one.

---

## 3. Architecture

```
CSV -> profiler (pandas, no model) -> fact sheet (JSON) -+-> agent grounding
                                                         +-> harness ground truth
                                                         +-> profile cache key

question -> agent -> tools -> Answer + QueryRecords -> checks -> report
```

**Fact sheet.** The profiler computes dtypes, null counts and rates, distinct
counts, numeric summaries with quartiles and IQR outlier counts, top-k
categoricals, and a Pearson correlation matrix. The important property is that
every leaf is addressable by a dotted path: `columns.Age.null_rate`,
`columns.Age.numeric.mean`, `correlations.Age.Fare`, `columns.Sex.top_k[1].count`.
That addressability is what turns verification into a dictionary lookup instead
of prose interpretation.

**Tool surface (three tools).** `run_sql` for read-only SELECT over an in-memory
SQLite copy; `get_column_profile` for distributional statistics;
`lookup_data_dictionary` for column semantics.

**Agent loop, two phases.** Phase one is an unconstrained tool loop with a
5-call cap. Phase two is a single schema-constrained call with no tools that
emits the answer contract. I separated them so a malformed contract is
unambiguously a reporting failure rather than an analysis failure. With the
schema applied throughout, every intermediate utterance would also have to be
valid JSON and the two failure modes become indistinguishable.

**Answer contract** (pydantic, enforced via structured outputs):

```
Answer:      answer_text, claims[], columns_referenced[], refused, refusal_reason
Claim:       text, value, unit, derived_from
derived_from: {source:"profile", path} | {source:"query", query_id, row, column}
```

`unit` is required. Without it 0.384 and 38.4 are the same assertion and the
checker generates false failures on correct answers.

---

## 4. Design decisions

| Decision | Rejected | Reasoning |
| --- | --- | --- |
| Precomputed fact sheet | Model computes its own statistics | Without an independently computed reference there is nothing to verify against |
| SQL as the only query surface | pandas / arbitrary Python execution | No sandbox needed; a SQL string is loggable, auditable and re-runnable; gold values become reference queries in the same language |
| Structured claims with provenance | Regex numbers out of prose | Text extraction is fragile and cannot detect a fabricated source at all |
| Query ids issued by the executor | Model reports which queries it ran | A model can misreport its own history, and self-reported provenance is the thing under test |
| Two-phase loop | Single schema-constrained loop | Decouples analysis failure from serialisation failure |
| Lexical retrieval over data dictionaries | Embeddings + vector store | Corpus is ~2KB per dataset; Anthropic has no first-party embeddings endpoint, so vectors would mean a second inference provider to search a page of column definitions |
| PII columns excluded from the SQLite table | Filtering SQL text for column names | Text filtering is defeated by aliasing, subqueries and `SELECT *`. Exclusion is structural: no query can return them however written |
| SDK retries + own repair retry | Wrapping everything in tenacity | The SDK already retries 429/5xx/timeouts with backoff; duplicating it doubles the effective attempt count. Schema-validation failures arrive as healthy 200s the transport layer cannot see |
| `output_config.effort` for determinism | `temperature=0` | Opus 5 and Sonnet 5 reject `temperature`/`top_p`/`top_k` with a 400 |

**Retry split, specifically.** Transport failures are the SDK's job and are left
to it with `max_retries` set explicitly and every attempt logged. My own retry
handles the case the SDK is blind to: a 200 whose body fails the pydantic
contract. That path feeds the validation errors back with a repair prompt, up to
two attempts at 1s and 2s backoff. Provider-side refusals (`stop_reason ==
"refusal"`) raise a distinct exception type so they can never be conflated with
an analyst refusal, which is an ordinary successful answer.

**Cache keys are the subtle part.** The profile key includes `profiler_version`;
omit it and a changed profiler silently serves stale fact sheets with nothing
erroring. The answer key includes model, effort and degrade mode; omit the model
and a `model:tiny` run gets served Opus answers and the regression demo reports
a result that never happened. Both have regression tests.

**Privacy is enforced structurally.** Query results are sent to the model, so
the control that matters is what can appear in a result at all. Candidate-PII
columns are never loaded into the table, the connection runs `PRAGMA query_only`,
and statements are validated as single SELECTs. Any one control would suffice.
Metadata for withheld columns still reaches the model via the fact sheet so it
can explain *why* a column is unavailable rather than claiming it does not exist.

---

## 5. Evaluation design

22 cases across five categories, each mapped to an independently removable
capability: `sql_aggregate` (6), `profile_stat` (4), `contamination` (4),
`semantic` (3), `refusal` (5).

**Gold values are derived, not typed.** Each case states its expected answer as
a reference query (constrained to return exactly 1x1) or a fact sheet path,
resolved against the committed data at run time. Hand-typed gold rots silently
when data changes. The risk this introduces is a reference query that is itself
wrong, so resolved values are snapshotted to `gold_snapshot.json`, committed, and
diffed on every run.

**Claim verification distinguishes three outcomes**, because they have different
causes and different fixes:

- `fabricated_provenance` - the cited path or query id does not exist
- `transcription_error` - the source exists but disagrees with the stated value
- unregistered claim - a number in prose that appears in no claim

That third check exists because without it the contract is trivially bypassable:
the model writes "roughly 38% survived" and registers nothing.

**Tolerance.** Counts compare exactly. Floats round the source value to the
precision the claim states, so 29.7 matches a true 29.69911 and 29.8 does not.
This handles natural rounding without an arbitrary epsilon that would itself need
defending. A `percent` unit additionally licenses a x100 reading of a 0-1 source.

**Contamination control.** Titanic is heavily reproduced online, so a model can
answer questions about it without reading the file, which would make a grounding
failure invisible. `titanic_variant.csv` is built with a fixed seed: 20% of rows
dropped, `Sex`->`Gender`, `Pclass`->`TicketClass`, nulls injected into `Fare`.
Published figures no longer hold, so matching one is evidence of recall rather
than reading.

**Tests are non-circular by construction.** `test_profiler.py` asserts published
properties of the Kaggle Titanic split (891 rows, 342 survivors, 577/314 split,
177 age nulls, max fare 512.3292) which come from outside the codebase, so a
profiler bug cannot make them pass. `test_agent.py` drives the loop with a
scripted stub LLM, so tool dispatch, the step cap, prompt construction, degrade
modes and cache keys are all tested independent of live model behaviour. None of
the 134 tests need an API key.

---

## 6. Results

| Category | Baseline | `no-sql` | `no-profile` | `no-grounding` | `model:tiny` |
| --- | --- | --- | --- | --- | --- |
| sql_aggregate | 5/6 | **1/6** | 4/6 | **0/6** | 4/6 |
| profile_stat | 4/4 | 3/4 | 3/4 | **0/4** | **1/4** |
| contamination | 3/4 | 3/4 | 4/4 | **1/4** | 4/4 |
| semantic | 3/3 | 2/3 | 2/3 | **0/3** | 3/3 |
| refusal | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| **Total** | **20/22** | 14/22 | 18/22 | 6/22 | 17/22 |
| Judge mean | 4.9 | 4.3 | 4.9 | 4.2 | 4.6 |
| Fabricated provenance | 0 | 0 | 0 | 0 | 0 |
| Transcription errors | 1 | 2 | 1 | 0 | 4 |

**Single runs vary.** An earlier baseline on identical code scored 21/22. These
models reject `temperature`, so no determinism control exists and a one-or-two
case difference is sampling noise, not signal. Reporting a mean and range over
several runs per mode is the correct fix and is on the list below.

**The single baseline failure is real.** `agg-06` asked how many 311 requests
are not closed. The model returned a per-status breakdown summing to exactly the
expected 11,043 but never stated the total. It computed correctly and answered a
slightly different question. The rule caught it; the judge scored it 4/5.

**Caching, measured at the call site:**

| Layer | Cold | Warm |
| --- | --- | --- |
| Profile, 25k rows x 44 cols | 245 ms | 0.18 ms |
| Full 22-case eval | 346.7 s, 173k tokens | 2.1 s, 0 tokens |

The second row had a real development effect: re-scoring the whole suite after a
checker change cost nothing, which is what made it affordable to keep correcting
the evaluation logic rather than living with its first version.

---

## 7. What the experiment disproved

I recorded degrade-mode predictions before running them. Two were wrong and both
are left in the record.

**`no-profile` did not collapse `profile_stat`.** My stated assumption was that
SQL could not compute null rates, distinct counts or correlation. It can, with
enough algebra, and the model simply did. The consequence is that the profiler's
*runtime* role is narrower than I designed it to be: it remains load-bearing as
the harness's ground truth and as the cache unit, but as a live capability the
model routes around it. The only thing `get_column_profile` uniquely provides is
metadata for withheld columns.

**`model:tiny` did not degrade broadly.** Substituting Haiku 4.5 for Opus 5 cost
three cases, both in `profile_stat`, where the smaller model produced the run's
only transcription error (citing a row-count cell while claiming a correlation
value) and failed to register a number it had asserted in prose. Refusals were
untouched.

Together these point at something I would not have found without running it:
**for this workload, tool access dominates model capability.** Withholding a tool
costs up to fourteen cases; removing five-sixths of the model's unit cost costs
three. Two implications: the cheaper model is plausibly viable in production here,
and my case set is sharp at capability regressions and blunt at model-quality
regressions.

**Refusals scored 5/5 in every mode**, including with no data access at all and
on the smallest model. Refusal behaviour is prompt-governed rather than a
function of what the model can compute. Good for safety; it also means the
refusal category carries no grounding signal.

**Judge spot-check.** I hand-graded five verdicts and agreed with four. More
usefully, the two layers covered each other's blind spots: `prof-02` passed every
rule check because all four claims verified exactly, but the prose contained a
corrupted fragment ("Pearson r rrows with a non-null Age") that only the judge
caught, scoring it 2/5. Conversely the judge rated the run's one genuine failure
4/5. That is the argument for keeping both rather than picking one.

---

## 8. Defects found during development

Recorded because the pattern is informative: most were found by the harness or by
first contact with the live API, not by reading code.

| Defect | Found by | Impact if shipped |
| --- | --- | --- |
| PII rule flagged `TicketClass`, `agency_name`, `complaint_type` | Running the profiler on real data | Would have withheld core analytical columns and made most cases unanswerable |
| `cont-01` gold and forbidden values differed by 0.003 | Gold resolver output | A correct answer of "0.74" matches both; case could not discriminate |
| `oneOf` rejected by the schema validator | First live call | Every structured-output call 400s |
| `top_k` not addressable by index | `no-sql` degrade run | Harness reported fabricated provenance for valid citations, making a degrade run fail for the wrong reason |
| Filter literals (`SibSp + Parch > 0`) counted as unregistered claims | Baseline run | Three correct answers failed |
| Haiku 4.5 rejects `output_config.effort` | Pre-flight probe before the `model:tiny` run | All 22 cases would have 400'd |

The last one is the generalisable lesson: a degrade path that swaps models cannot
assume a shared request surface. `supports_effort()` now gates the parameter per
model family, with tests.

---

## 9. Limitations

- The unregistered-number check is heuristic. It exempts backticked spans,
  identifier-attached digits, four-digit years, filter literals following a real
  column, and digits in the dataset name. Each exemption was added in response to
  an observed false positive. It under-reports rather than over-reports.
- The judge shares a model family with the system under test. Bias reduced, not
  eliminated.
- PII detection is name-and-cardinality heuristics; it would miss sensitive data
  in a blandly named, moderate-cardinality column. `incident_zip` and
  `PassengerId` are explicit judgment calls documented in `architecture.md`.
- Lexical retrieval fails when question and dictionary share no vocabulary, and
  does not scale past a few dozen columns.
- Single-turn only. No conversational refinement, which simplifies evaluation
  substantially but is not how the tool would be used.
- Three pinned datasets, not arbitrary CSVs, because each needs a hand-written
  data dictionary.
- 22 cases is enough for the regressions it was designed around; it is not a
  full quality measurement, and section 7 shows it is weak on model
  quality specifically.
- `demo_app.py` has no test coverage. It contains no analysis logic, so a fault
  there misdisplays rather than miscomputes.

---

## 10. Next steps

**Near term, by value:**

1. **Add a `derived` provenance type** naming its operands, so a legitimately
   computed quantity such as `713 - 677` has somewhere to point. This is the
   cause of one of the two remaining baseline failures, and it is a schema gap
   rather than a model error.
2. **Report a mean and range over several runs per mode** instead of single
   runs. Sampling variance is currently indistinguishable from real change at
   the one-or-two case level, which limits what the harness can be used to
   conclude.
3. **Second judge from a different vendor**, with inter-rater agreement
   measured. Removes the same-family bias directly.
4. **Replace the regex unregistered-number check with a parse** of the rendered
   answer. Removes most of the heuristics and closes the remaining bypasses.
5. **Multi-step cases.** The current set is largely single-query. Dependent
   multi-step reasoning is where agents typically fail and I am not testing it.
6. **Model-sensitivity cases.** Section 7 showed the set is blunt on model
   quality. Adding cases that require genuine reasoning rather than a correct
   query would give the harness a second axis.

**Medium term:**

7. **Generate data dictionaries** from column statistics plus a short human
   note. This is the main blocker to arbitrary CSVs and turns the project from a
   demonstration into something usable.
8. **Multi-turn support**, with conversation state in the cache key.
9. **Route by difficulty**, defaulting to Haiku and escalating to Opus on
   harder questions. The evaluation suggests significant cost reduction at low
   quality risk, and the measurement to verify that is already in place.

**Production prerequisites:** row-level access control, PII detection beyond
name heuristics, an audit log of executed SQL, and a review of what is sent to a
third-party API against the applicable data policy.

---

## 11. What I would highlight

The agent itself is not the interesting part; it is a fairly standard tool-use
loop. The interesting part is that the system is built so its failure mode is
detectable, and that when I tested that claim rigorously it disproved two of my
own design assumptions and I changed my conclusions rather than the predictions.
The evaluation was not a formality run at the end to confirm what I already
believed.
