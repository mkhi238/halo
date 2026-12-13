---
name: evaluate-database
model: sonnet
description: Audit the formulation DuckDB store - row counts per table, orphaned or malformed rows, benchmark table sizes and API-call count. Use when the user types /evaluate-database or asks whether the database is consistent. Not the unit tests (that is /tests).
---

# /evaluate-database

Read only; changes nothing. From the repo root:

```bash
~/formulation-env/bin/python -m src.data.maintenance.check_database
```

`--db PATH` picks another database (default `$FORMULATION_DATA_ROOT/formulation.duckdb`). The command prints JSON and exits 1 when any check in `issues` is non-zero.

## Report

Give the row count per table, the benchmark table sizes and the API-call count in one short list. Name each non-zero issue (orphan instances, orphan descriptions, orphan candidates, invalid truth, invalid generated instance count, invalid candidates, invalid family id) with its count; if all are zero, say so.
