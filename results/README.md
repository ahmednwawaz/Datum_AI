# Evaluation results

Full harness output for the runs reported in the project README. Each file is
the complete record for one run: every case, every check, every claim verdict
with its resolved source value, and the judge's score and reasoning.

| File | Mode | Score | Judge |
| --- | --- | --- | --- |
| `baseline.json` | none | 20/22 | 4.9 |
| `degrade_no-sql.json` | `run_sql` withheld | 14/22 | 4.3 |
| `degrade_no-profile.json` | `get_column_profile` withheld | 18/22 | 4.9 |
| `degrade_no-grounding.json` | both withheld | 6/22 | 4.2 |
| `degrade_model-tiny.json` | Haiku 4.5 substituted for Opus 5 | 17/22 | 4.6 |

All five were produced under prompt version 2.0.0 and scored by the same
version of the checker. Single runs carry sampling variance of a case or two;
see `ARCHITECTURE.md` section 4.4.

All five were scored by the same version of the checker. Earlier runs made
while the checker was still being corrected are not included, since their
scores are not comparable; the corrections are described in `ARCHITECTURE.md`.

To regenerate:

```bash
python -m datum eval --mode none
python -m datum eval --mode no-sql
python -m datum eval --mode no-profile
python -m datum eval --mode no-grounding
python -m datum eval --mode model:tiny
```

Working runs are written to `eval_runs/`, which is gitignored. The files here
are copied in deliberately.
