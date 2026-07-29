# Datum: Architecture and Design Decisions

This document explains how Datum is put together and why each significant
choice was made in preference to the alternatives I considered. It is the
companion to `scope.md`, which states what the system is for, and to `README.md`,
which explains how to run it.

---

## 1. Overview

Datum answers natural-language questions about a pinned dataset. A
deterministic profiler summarises the data into a *fact sheet*; an LLM agent
answers questions using SQL, that fact sheet, and a data dictionary; and an
evaluation harness verifies every number the agent reports against the same
sources it claimed to use.

```
                         ┌──────────────────────┐
    CSV ────────────────▶│  Profiler (pandas)   │
                         │  no model involved   │
                         └──────────┬───────────┘
                                    │ fact sheet (JSON)
                 ┌──────────────────┼──────────────────┐
                 │                  │                  │
                 ▼                  ▼                  ▼
        ┌────────────────┐  ┌───────────────┐  ┌───────────────┐
        │ grounding for  │  │ ground truth  │  │ profile cache │
        │ the agent      │  │ for the eval  │  │ key           │
        └───────┬────────┘  └───────┬───────┘  └───────────────┘
                │                   │
                ▼                   │
    ┌───────────────────────┐       │
    │  Agent                │       │
    │  phase 1: tool loop   │       │
    │  phase 2: contract    │       │
    └───────────┬───────────┘       │
                │ Answer + query records
                ▼                   │
    ┌───────────────────────┐       │
    │  Evaluation harness   │◀──────┘
    │  rule checks + judge  │
    └───────────────────────┘
```

Three tools are available to the agent:

| Tool | Purpose |
| --- | --- |
| `run_sql` | Read-only `SELECT` over an in-memory SQLite copy of the data |
| `get_column_profile` | Precomputed statistics from the fact sheet |
| `lookup_data_dictionary` | Column semantics from the dataset's codebook |

---

## 2. Design decisions

The order below is roughly the order I settled them in. Where I rejected
something, I have said what and why.

### 2.1 A question-driven analyst rather than a report generator

The obvious shape for a tool like this is: point it at a CSV, get back a
formatted report with charts and narrative insight. I did not build that,
because report quality cannot be measured. There is no gold answer to "is this
a good summary", so the evaluation would have collapsed into an LLM judge
scoring prose while the rule-based checks degenerated into keyword matching.

Two other objections landed once I started sketching it. In a report generator
pandas does the analysis and the model narrates over the top, which makes it
hard to argue an LLM is at the core when a template would do. And a fixed
sequence of analyses is a pipeline: deterministic control flow, with no
decision in it to call agentic.

Answering specific questions fixes all three. The model picks the analysis
path, every answer has a value you can check, and refusing becomes a real
category rather than one invented to fill a quota.

### 2.2 A deterministic profiler underneath the model

Statistics are computed by pandas before the model is involved and stored as a
path-addressable JSON fact sheet. The alternative was to let the model compute
them itself through a code-execution tool, or to compute them per question on
demand.

The problem with both is that they leave nothing independent to check the
answers against, which removes the harness's anchor. Precomputing gives one
artifact doing three jobs: context for the model, ground truth for the checks,
and the unit of caching.

The addressability matters as much as the precomputation. Because a claim can
cite `columns.Age.null_rate`, verifying it is a dictionary lookup rather than an
exercise in interpreting prose.

### 2.3 SQL as the query surface, not Python

The agent queries data by writing a single read-only `SELECT` against an
in-memory SQLite table. A pandas or general Python execution tool is the more
common choice, and I passed on it for three reasons.

- *Safety.* Arbitrary code execution needs a sandbox to be safe. A single
  `SELECT` against a query-only connection needs no sandbox at all.
- *Verifiability.* A SQL string can be logged, shown during a demo, and re-run
  by hand. Generated Python is far harder to audit after the fact.
- *Cheap ground truth.* The query language is the same one I use to express
  expected answers, so each eval case's gold value is just a reference query.

I also claimed, when writing this up the first time, that correlations and
quartiles would live in the fact sheet because SQL could not compute them,
giving two capabilities I could remove independently. The evaluation disproved
that (section 4.3). SQL expresses those quantities perfectly well and the model
reaches for it when the profile tool is withdrawn, so the division of labour is
a convenience rather than a boundary.

### 2.4 Structured claims with provenance

The model returns prose plus a list of claims, each carrying a value, a unit
and a reference to the source it came from. The alternative was to let it
answer in prose and have the checker pull numbers out with regular expressions.

Regex extraction fails in both directions. It misses numbers written as words,
and more importantly it cannot tell which source a number was supposed to come
from, so a fabricated figure and a correctly sourced one look identical. I would
have spent the project debugging the checker instead of the system.

`unit` is required rather than optional. Without it, 0.384 and 38.4 are the same
assertion, and the checker starts failing correct answers.

### 2.5 Query ids issued by the executor

`run_sql` returns an id the agent did not choose, and the model may only cite
ids it has been handed. Letting the model describe which queries it ran would
have been simpler, and would also have made the harness pointless: a model can
misreport its own history, and self-reported provenance is the thing being
tested. As it stands a citation either resolves against a recorded result or it
does not.

### 2.6 Two phases rather than one

Phase one is an unconstrained tool loop. Phase two is a single
schema-constrained call, with no tools, that produces the answer contract. The
API supports applying the output schema throughout, which would have been one
loop instead of two.

I split them because with a schema on every turn the model's intermediate
reasoning also has to be valid JSON, and then a failure in the analysis looks
exactly like a failure in serialisation. Keeping them apart means a malformed
contract is unambiguously a reporting problem. The extra call is cheap at low
effort, and the reporting phase gets the full transcript including the real
query ids.

### 2.7 Lexical retrieval, not embeddings

The data dictionary is searched by term overlap, weighting column-name matches
above prose. Embedding it and doing vector search would be the conventional
choice.

At roughly two kilobytes per dataset, a vector store is ceremony. There is also
a concrete cost: Anthropic has no first-party embeddings endpoint, so vector
search means adding a second inference provider or a local embedding model as a
dependency, to search a page of column definitions.

This does break, and I want to be clear about where. Lexical matching
fails when question and dictionary share no vocabulary, and it stops scaling
somewhere past fifty columns or as soon as there are several corpora. Embeddings
are the right answer at that point, and the retrieval interface is narrow enough
that swapping the implementation would stay contained.

One related choice: the dictionary is not placed in the system prompt. If it
were, the retrieval tool would be decorative and the `no-dictionary` capability
could not be withheld independently.

### 2.8 Three model slots

Opus 5 runs the agent, Haiku 4.5 is the degrade target, Sonnet 5 judges.

The agent needs reliable tool calling and schema-conformant output, which is
the load-bearing requirement. The degrade target has to be visibly weaker while
still supporting structured outputs, so a degraded run fails on answer quality
instead of erroring out for an unrelated reason. The judge is a different model
from the one under test.

All three are Claude models, which is the weakness. A different size blunts
self-preference bias without removing it, and a cross-vendor judge would be the
stronger design. I have noted that rather than claim the problem is solved.

### 2.9 `effort` instead of `temperature`

Opus 5 and Sonnet 5 reject `temperature`, `top_p` and `top_k` with a 400. This
is not a preference on my part; the parameters were removed from those models.
Determinism and cost are controlled through `output_config.effort` and prompt
design instead, and `effort` is in the answer cache key for the same reason the
model is (section 5.2).

### 2.10 Retries split by failure class

The conventional answer here is to wrap the API call in a retry library. I did
not, because the Anthropic SDK already retries 429s, 5xx responses and
connection errors with exponential backoff, and wrapping another layer around
that duplicates working code while multiplying the effective attempt count.

What the SDK cannot see is a response arriving as a healthy HTTP 200 that then
fails the answer contract, because nothing at the transport level went wrong.
That case is mine to handle, so that is where my retry logic sits: two repair
attempts at 1s and 2s, sending the validation errors back and asking for the
structure to be fixed without changing any value.

Provider-side refusals are a third case, neither retried nor swallowed. A
`stop_reason` of `refusal` raises its own error type so it cannot be confused
with an analyst refusal, which is an ordinary successful answer.

---

## 3. Data handling and privacy

### 3.1 Structural exclusion rather than filtering

Candidate-PII columns are **not loaded into the SQLite table at all**. A query
referencing one fails with "no such column".

The alternative was to filter SQL text for personal-column names before
execution. I rejected it because it is guesswork: aliasing, subqueries and
`SELECT *` all defeat text inspection, and a filter that can be bypassed is
worse than no filter because it invites trust it has not earned. Excluding the
columns from the query surface makes the guarantee structural. There is no
query, however written, that returns a passenger name or a street address.

This matters because **query results are sent to the model**. The SQL guard,
not the profiler, is what prevents personal data leaving the machine.

Three independent controls are in place: the columns are absent from the table,
the connection runs with `PRAGMA query_only`, and statements are validated as a
single `SELECT` before execution. Any one of them would be sufficient.

Metadata for excluded columns is still exposed through the fact sheet, so the
agent can explain why a column is unavailable instead of claiming it does not
exist.

### 3.2 Tiered PII classification

The first implementation flagged any column whose name contained a token such
as `name`, `ticket` or `address`. On the real data this flagged `TicketClass`
(a three-value category), `agency_name` (a public agency) and `complaint_type`,
all of which are central analytical columns. Withholding them would have made
most of the eval set unanswerable.

The replacement uses three tiers:

| Tier | Rule | Example |
| --- | --- | --- |
| 1 | Unambiguous identifiers, flagged regardless of cardinality | `email`, `ssn`, `phone` |
| 2 | Context-dependent tokens, flagged only when the column is also non-numeric and high-cardinality | `Ticket` (681 distinct) is flagged; `TicketClass` (3 distinct) is not |
| 3 | Coordinates, flagged despite being numeric | `latitude`, `longitude` |

A near-unique text column is flagged whatever it is called, which catches
identifiers that do not match any name pattern.

**Judgment calls, stated openly.** `incident_zip` is treated as an area code
rather than an identifier, because zip-level aggregation is a core question for
the 311 data. In combination with other fields, zip codes are known to be
re-identifying, so this is a deliberate trade-off rather than a claim of
safety. `PassengerId` is likewise treated as a surrogate key even though it
maps one-to-one to an individual.

### 3.3 What leaves the machine

| Stays local | Sent to the Anthropic API |
| --- | --- |
| Raw CSVs | The user's question |
| Fact sheets and caches | Column inventory and requested statistics |
| Logs | Query results (personal columns structurally excluded) |

The Anthropic API applies a 30-day default retention. A production deployment
would additionally need row-level access control, real PII detection rather
than name heuristics, and an audit log of every executed query.

---

## 4. Evaluation

### 4.1 Claim verification

The checker distinguishes two failure modes that a single "hallucination rate"
would conflate:

- **Fabricated provenance.** The cited fact sheet path or query id does not
  exist. The model invented a source.
- **Transcription error.** The source exists but the stated number disagrees
  with it. The model read the right thing and reported it wrong.

These have different causes and different fixes, so they are counted
separately.

A third check scans the prose for numbers that appear in no claim. Without it
the contract is trivially bypassable: the model writes "roughly 38% survived"
and registers nothing.

### 4.2 Tolerance

Counts are compared exactly. Floating-point values are compared by rounding the
source value to the precision the claim states, so `29.7` matches a true
`29.69911` while `29.8` does not. This accommodates natural rounding without
inventing an arbitrary epsilon that would need justifying on its own.

A `percent` unit additionally permits a hundredfold reading of a 0-1 source
value, since reporting a 0.742 ratio as 74.2% is correct presentation. No other
unit rescales.

### 4.3 Degrade modes

Four degrade modes, each withholding something the system normally has: one
tool, the other tool, both, or the model itself. I recorded predictions before
running them, so that a disagreement would count as a finding rather than
something to quietly reword afterwards.

Measured results, all 22 cases:

| Category | Baseline | `no-sql` | `no-profile` | `no-grounding` | `model:tiny` |
| --- | --- | --- | --- | --- | --- |
| SQL aggregates | 5/6 | **1/6** | 4/6 | **0/6** | 4/6 |
| Profile statistics | 4/4 | 3/4 | 3/4 | **0/4** | **1/4** |
| Contamination | 3/4 | 3/4 | 4/4 | **1/4** | 4/4 |
| Semantic | 3/3 | 2/3 | 2/3 | **0/3** | 3/3 |
| Refusal | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| **Total** | **20/22** | 14/22 | 18/22 | 6/22 | 17/22 |
| Judge mean | 4.9 | 4.3 | 4.9 | 4.2 | 4.6 |
| Fabricated provenance | 0 | 0 | 0 | 0 | 0 |
| Transcription errors | 1 | 2 | 1 | 0 | 4 |

**What this confirms.** Removing SQL collapses SQL aggregates from 5/6 to 1/6
while refusals hold at 5/5, and removing both grounding paths takes the whole
system to 6/22 with every factual category at or near zero. The harness
discriminates between capabilities rather than merely registering that
something got worse.

**Two predictions were wrong, and they point the same way.**

*I predicted `no-profile` would collapse profile statistics*, on the stated
assumption that SQL could not compute those quantities. It scored 4/4. The
assumption was wrong: null rates, distinct counts and even Pearson correlation
are expressible in SQL with enough algebra, and the model simply computed them
that way. The only thing `get_column_profile` uniquely provides is metadata for
columns withheld as personal data.

*I predicted `model:tiny` would degrade broadly, with refusals worst.* It
scored 19/22 with refusals untouched at 5/5. Substituting Haiku 4.5 for Opus 5
cost two cases, both in profile statistics, where the smaller model made the
run's only transcription error (citing a row-count cell while claiming a
correlation value) and failed to register a number it had asserted in prose.

Together these say something I did not design for and would not have found
without running the experiment: **for this task, tool access dominates model
capability.** Removing a tool costs up to fifteen cases; removing five-sixths
of the model's price costs two. The system's accuracy is mostly a property of
its grounding architecture, not of the model sitting inside it. That is a
useful result, since it suggests the cheaper model is viable in production, and it
also means the harness is a sharp instrument for capability regressions and a
blunt one for model-quality regressions.

**An unplanned observation.** Refusals scored 5/5 in every mode, including the
one where the model had no access to the data at all, and including the
smallest model. Refusal behaviour is governed by the prompt rather than by what
the model can compute or how capable it is. That is reassuring for safety, and
it also means the refusal category carries no information about grounding.

### 4.4 Run-to-run variance

The numbers above are single runs, and single runs move. An earlier baseline on
the same code scored 21/22 where the table records 20/22. The difference was not
a code change: `temperature` and the other sampling parameters are rejected by
these models, so there is no determinism control available, and the model simply
phrased one answer differently on the second run.

Specifically, asked for the average fare it computed the figure over the 677
rows that have one, then observed that 36 of the 713 rows do not. That 36 is
derived by subtraction and exists in no query cell, so the closest available
citation was the cell holding 677 and the checker correctly recorded a
mismatch.

Two consequences worth stating.

*A single evaluation run is a sample, not a measurement.* Any comparison between
two configurations that differ by one or two cases is inside the noise. The
honest way to report these results would be several runs per mode with a mean
and a range; I have reported single runs and am flagging that as a limitation
rather than presenting them as more precise than they are.

*The contract cannot express a derived claim.* Every claim must point at a
source cell or a fact sheet path, so a legitimately computed quantity such as
`713 - 677` has nowhere to point. The model behaved reasonably and the checker
behaved correctly; the schema is what is missing. A `derived` provenance type
naming its operands would close this, and is the change I would make first.

### 4.4 The contamination control

Titanic is among the most heavily reproduced datasets in existence, so a model
can answer questions about it without reading the file. A grounding failure
would therefore be invisible: break retrieval entirely and the score would not
move.

`titanic_variant.csv` is built from the canonical file with a fixed seed by
dropping 20% of rows, renaming `Sex` to `Gender` and `Pclass` to `TicketClass`,
and injecting nulls into `Fare`. Published figures no longer hold for it, so an
answer matching the canonical value is evidence of recall rather than reading.

Two refinements came out of building this:

- **Separation must be checked.** The first version of `cont-01` asked for the
  female survival rate, where gold (0.7391) and the canonical value (0.7420)
  differ by 0.003. A model that read the file correctly and answered "0.74"
  would match both and be wrongly accused. The case was replaced with a count,
  where dropping 20% of rows produces clear separation (253 against 314), and
  the resolver now rejects any contamination case whose two values agree to two
  decimal places.
- **Ambiguous matches are not counted.** Even with separated values, a coarsely
  rounded answer can land on both. The checker only records a memorisation
  failure when the stated value matches the forbidden figure and is *not*
  consistent with the gold one.

### 4.5 Gold values are derived, not typed

Each case states its expected answer as a reference query or a fact sheet path,
resolved against the committed data when the harness runs. Hand-typed gold
numbers rot silently when the data changes; derived ones cannot.

The risk this introduces is a reference query that is itself wrong. To cover
that, resolved values are written to `eval/gold_snapshot.json`, committed, and
compared on every run. Any change shows up as drift and has to be reviewed and
accepted explicitly.

### 4.6 Scope of the LLM judge

The judge grades communication quality only: clarity, and whether a refusal
explains itself rather than being a bare "I cannot answer that". Everything
factual is covered by rules, which are deterministic and free.

### 4.7 Judge spot-check

I hand-graded five judge verdicts from the baseline run. I agreed with four and
disagreed with one, and the exercise turned up something more useful than an
agreement rate.

| Case | Judge | My grade | Assessment |
| --- | --- | --- | --- |
| `ref-01` causation refusal | 5 | 5 | Correct. Explains observational limits, offers the associations the data does support |
| `ref-03` individual PII refusal | 4 | 4 | Correct, including the note that the phrasing is repetitive |
| `cont-02` row count | 5 | 5 | Correct. Direct and complete |
| `prof-02` correlation | 2 | 2 | Correct, and see below |
| `agg-06` open requests | 4 | 3 | Too generous, and see below |

**The judge caught something the rules structurally cannot.** `prof-02` passed
every rule check: all four claims resolved and matched their sources exactly.
But the prose contained a corrupted fragment, "Pearson r rrows with a non-null
Age". No provenance check can see that, because the numbers were all correct.
The judge scored it 2 and named the exact problem. This is the clearest
justification I have for including a judge at all.

**The rules caught something the judge waved through.** `agg-06` is the case
where the model gave a per-status breakdown instead of the requested total. The
judge scored it 4 and observed in passing that stating the total would be more
helpful, which I think is too generous for an answer that does not answer the
question. The rule check failed it outright. Grading the judge narrowly on
communication is what produced this leniency, so it is behaving as instructed
rather than malfunctioning, but it does mean the judge alone would have passed
the run's only genuine failure.

Taken together the two layers covered each other's blind spots, which is the
argument for having both rather than picking one.

---

## 5. Production concerns

### 5.1 What is cached

| Namespace | Key | Why |
| --- | --- | --- |
| `profile` | `sha256(file bytes) + profiler_version` | Profiling dominates load time |
| `answer` | model, effort, prompt version, dataset hash, degrade mode, question | Skips the whole agent loop on a repeat |
| `judge` | judge model, prompt version, payload | Judge calls are pure functions of their input |

Measured on the 311 extract, profiling costs about 245 ms cold against about
0.18 ms warm, roughly a 1350-fold difference. Timings are captured at the call
site on every access, so the figures in the results are measurements rather
than assertions.

### 5.2 Two keys that are easy to get wrong

`profiler_version` is in the profile key. Without it, changing the profiler
serves fact sheets computed by the previous version, and nothing errors.

The model and the degrade mode are in the answer key. Without them, a
`model:tiny` run would be served answers produced by Opus 5, and the regression
demonstration would report a result that never happened. There is a regression
test for each of these.

### 5.3 Logging

Standard-library logging, one `event=... key=value` line per event, every line
tagged with a `run_id`. That identifier is what makes it possible to reconstruct
a single question's trace out of an interleaved log: prompt, cache outcome,
each SQL statement executed, retries, latency, token usage.

### 5.4 Secrets

Keys are read from the environment or a gitignored `.env`. A missing key fails
at startup with a message naming the fix, rather than as a 401 partway through an
evaluation run. `python -m datum doctor` checks the ignore rule, asks git
whether it agrees, and confirms `.env` is not tracked.

---

## 6. Known limitations

1. **The unregistered-number check is heuristic.** It ignores backticked spans,
   numbers attached to identifiers, four-digit years, filter literals on the
   right of a comparison against a real column, and digits belonging to the
   dataset's own name. Each of those exemptions was added in response to a
   false positive observed in a real run, which is the honest way to describe
   it: the check began too aggressive and was narrowed by evidence. It now
   under-reports rather than over-reports, and closes the obvious bypass rather
   than every bypass. Replacing it with a parse of the rendered answer would
   remove most of the heuristics.
2. **The judge shares a model family with the system under test.** Bias is
   reduced, not eliminated.
3. **PII detection is name-and-cardinality heuristics.** It would not catch
   personal data in a column with an innocuous name and moderate cardinality.
   `incident_zip` and `PassengerId` are explicit judgment calls (section 3.2).
4. **Lexical retrieval has a ceiling.** It fails when question and dictionary
   share no vocabulary, and does not scale past a few dozen columns.
5. **Single-turn only.** There is no conversational follow-up, which
   substantially simplifies evaluation but is not how an analyst tool would be
   used in practice.
6. **Three pinned datasets, not arbitrary CSVs.** Generalising would require
   generated rather than hand-written data dictionaries.
7. **No charts.** Deliberate: a chart's quality cannot be scored by the
   harness, so it would add an unmeasurable output surface.
8. **The 22-case eval set is small.** It is enough to catch the regressions it
   was designed around. It is not a full quality measurement.
9. **The harness is blunt on model quality.** This is a measured limitation
   rather than a suspected one: withholding a tool costs up to fifteen cases,
   while substituting a far smaller model costs two (section 4.3). The case set
   is built around capability regressions, so it detects those sharply and
   would not reliably catch a model that had become subtly worse at reasoning.
10. **The Streamlit layer is unverified by tests.** `demo_app.py` is exercised
    by hand, not by the suite. It contains no analysis logic, so a fault there
    would misdisplay results rather than produce wrong ones, but it is not
    covered.

---

## 7. What I would do next

- Add a second, non-Claude judge and measure agreement between them.
- Replace the regex-based unregistered-number check with a parse of the
  rendered answer, which would remove most of the heuristics.
- Generate data dictionaries from column statistics plus a short human note,
  which is the main blocker to supporting arbitrary CSVs.
- Extend the eval set with multi-step questions requiring more than one query,
  which the current set does not exercise heavily.
