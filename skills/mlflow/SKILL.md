---
name: mlflow
description: Open the local MLflow dashboard of the formulation project's eval metrics (held-out test set and public benchmarks, base vs SFT, Gemma and Nemotron). Starts the server if it is down and prints the links. Use when the user types /mlflow or asks for the MLflow dashboard or its link.
---

# /mlflow

Read only; changes nothing in the store. From the repo root:

```bash
M=$HOME/formulation-data
curl -s -o /dev/null http://127.0.0.1:5000/ || {
  nohup $M/mlflow-ui-env/bin/mlflow server --backend-store-uri sqlite:///$M/mlflow/mlflow.db \
    --host 127.0.0.1 --port 5000 >> $M/logs/mlflow-ui.log 2>&1 &
  until curl -s -o /dev/null http://127.0.0.1:5000/; do sleep 2; done
}
curl -s -o /dev/null http://127.0.0.1:5050/health || {
  nohup env TMPDIR=$M/tmp $HOME/formulation-env/bin/python -m src.eval.dashboard_app \
    --host 127.0.0.1 --port 5050 >> $M/logs/dashboard-app.log 2>&1 &
  until curl -s -o /dev/null http://127.0.0.1:5050/health; do sleep 1; done
}
echo "http://127.0.0.1:5050/"
```

## Where the metrics come from

- `test/*`: the held-out SFT test set (547 rows), logged by `src.posttraining.sft.watch_run` at the checkpoint's step (step 0 is the base model).
- `benchmark/<source>/pass_rate|num_passed|num_unverified`: the public benchmarks (IndustryOR, Mamo-Complex, OptMATH first), logged by the benchmarks agent's grading at the checkpoint's step.

- Benchmark runs are their own MLflow runs, named `bench/<gemma|nemotron>/<base|sft>/<duckdb run_id>`, built from DuckDB by `python -m src.eval.benchmark_dashboard`. `benchmark/combined_3_hard/*` (also logged as `benchmark/headline/*`) totals IndustryOR + Mamo-Complex + OptMATH, `benchmark/macro_3_hard/pass_rate` and `benchmark/macro_all/pass_rate` average the per-benchmark pass rates, and `benchmark/all/*` covers every current source. Old runs are renamed `superseded/bench/...` and tagged `bench.status=superseded`. The labels live in DuckDB `evals.superseded`.
- `src/eval/dashboard_app.py` (page in `src/eval/dashboard_app.html`) serves the 5-page dashboard on `http://127.0.0.1:5050/`, reading DuckDB and the MLflow sqlite file read-only (Page 1: accuracy of the 4 models per benchmark with Combined (3 Hard) micro and macro; Page 2: error breakdown and rates; Page 3: Base vs SFT diff; Page 4: training curves, held-out test set, hyperparameters and `repro.*` tags; Page 5: DuckDB Explorer, SELECT only). A running dashboard keeps the page it loaded at start; restart it to pick up an edit to the HTML.

## Report

Give only the single dashboard link (`http://127.0.0.1:5050/`). Do not list individual run links.
