---
name: evaluate-results
model: sonnet
description: Evaluate benchmark results imported into the evals schema - pass rate per paradigm, run, model and benchmark, and the commonest failure reasons. Use when the user types /evaluate-results or asks how a model scored on MILP or CP benchmarks. Not the unit tests (that is /tests) and not the data generator (that is /evaluate-data-generator).
---

# /evaluate-results

Read only; changes nothing. From the repo root:

```bash
uv run -q --no-project --python 3.12 --with duckdb --with pyyaml --with numpy --with scipy --with ortools --with python-sat --with httpx \
  python -m src.data.maintenance.evaluate_results
```

`--db PATH` picks another database (default `$FORMULATION_DATA_ROOT/formulation.duckdb`). Results get there through `python -m src.eval.results`.

## What the columns mean

- **results**: graded answers for the run, model and benchmark. **passed / failed / unverified**: the grader's verdict; unverified is a timeout or resource limit, not a wrong answer.
- **pass rate**: passed over passed plus failed. Unverified results are left out of the denominator.
- **Commonest failure reasons**: the grader's reason on failed results, top five per paradigm.

## Report

Paste the tables, then in one line each: the pass rate per model on each benchmark, and the commonest failure reason. Compare models only within one benchmark.
