---
name: evaluate-data-generator
description: Full evaluation of the formulation data-generation runs from the DuckDB store, per paradigm and per run - coverage, first-try pass, repair rate, passed rewordings, unverified, problems with a pass, failure kinds, cost per passed rewording and the spend ledger. Use when the user types /evaluate-data-generator or asks how the generation runs are doing. Not the unit tests (that is /tests).
---

# /evaluate-data-generator

Read only; changes nothing. From the repo root:

```bash
uv run -q --no-project --python 3.12 --with duckdb --with pyyaml --with numpy --with scipy --with ortools --with python-sat --with httpx \
  python -m src.data.pre_post_training.evaluate_data_generator
```

`--db PATH` picks another database (default `$FORMULATION_DATA_ROOT/formulation.duckdb`). The script always reads a copy of the database (never the live file, so it cannot block generation) and prints the snapshot time.

## What the columns mean

A run is a problem id without its index (`assignment-s1000` = assignment family, generator seed 1000). Smoke runs (small seeds) and scale runs stay separate; compare scale runs only.

- **described**: rewordings written. **formulated**: rewordings with at least one candidate (share of described).
- **first-try pass**: rewordings whose first attempt passed.
- **repaired**: first-attempt failures fixed by the repair attempt.
- **passed rewordings**: rewordings with a passing candidate, over formulated minus unverified. This is the yield: the training examples kept.
- **unverified**: final attempt timed out. Not a failure; excluded from the yield denominator.
- **per-attempt pass**: passed candidates over all candidates, repairs included.
- **problems with a pass**: problems with at least one passing rewording.
- **cost**: describe plus formulate. **$/passed**: cost per passed rewording.
- **Final failures by kind**: the last attempt of every rewording that never passed.
- **Spend ledger**: every API call, retries and failed calls included, so it can exceed the tables' costs.

Precision, recall and F1 do not apply: they need a label of true semantic correctness independent of the checker, and there is none. A pass means right status, objective and a feasible solution on every instance, not proof of a correct formulation. Use first-try pass and yield.

## Report

Paste the tables, then in one line each: the yield per scale run, any run below 80% yield, the commonest failure kind, and total spend against the $80 stop per provider.
