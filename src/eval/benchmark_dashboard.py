"""Benchmark scores of every graded run, base (evals schema) and SFT (sft schema), mirrored into MLflow as one run each,
with superseded runs and benchmark sets kept apart.

Run: python -m src.eval.benchmark_dashboard [--db PATH] [--mlflow URI]
     python -m src.eval.benchmark_dashboard supersede <schema> (<run_id> | --all-runs) [--benchmark B] --reason TEXT
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import duckdb
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

EXPERIMENT = "formulation-sft"
RESULT_SCHEMAS = {"evals": "base", "sft": "sft"}
HEADLINE = ("industryor", "mamo_complex", "optmath_bench")
MODEL_FAMILIES = ("gemma", "nemotron")
SUPERSEDED_DDL = """
CREATE TABLE IF NOT EXISTS evals.superseded (
    result_schema VARCHAR NOT NULL,
    run_id VARCHAR,
    benchmark VARCHAR,
    reason VARCHAR NOT NULL,
    marked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (run_id IS NOT NULL OR benchmark IS NOT NULL)
)
"""
DEFAULT_DB = Path.home() / "formulation-data" / "formulation.duckdb"
DEFAULT_MLFLOW = f"sqlite:///{Path.home() / 'formulation-data' / 'mlflow' / 'mlflow.db'}"


def mark_superseded(
    con: duckdb.DuckDBPyConnection, schema: str, run_id: str | None, benchmark: str | None, reason: str
) -> None:
    """Label a run, one benchmark of a run, or one benchmark in every run of the schema as superseded."""
    if schema not in RESULT_SCHEMAS:
        raise ValueError(f"unknown result schema {schema!r}; expected one of {sorted(RESULT_SCHEMAS)}")
    con.execute(SUPERSEDED_DDL)
    con.execute(
        "INSERT INTO evals.superseded (result_schema, run_id, benchmark, reason) VALUES (?, ?, ?, ?)",
        [schema, run_id, benchmark, reason],
    )


def model_family(model: str) -> str:
    matches = [family for family in MODEL_FAMILIES if family in model.lower()]
    if len(matches) != 1:
        raise ValueError(f"cannot tell the model family of {model!r}")
    return matches[0]


def run_scores(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """One entry per graded MILP run: its schema, model, whether it is superseded, and outcome counts per benchmark."""
    has_marks = con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE schema_name = 'evals' AND table_name = 'superseded'"
    ).fetchone()[0]
    marks = (
        con.execute("SELECT result_schema, run_id, benchmark FROM evals.superseded").fetchall() if has_marks else []
    )
    runs = {}
    for schema in RESULT_SCHEMAS:
        rows = con.execute(
            f"SELECT run_id, model, benchmark, result, count(*) FROM {schema}.milp GROUP BY ALL ORDER BY ALL"
        ).fetchall()
        for run_id, model, benchmark, result, count in rows:
            run = runs.setdefault(
                (schema, run_id), {"schema": schema, "run_id": run_id, "model": model, "counts": defaultdict(dict)}
            )
            run["counts"][benchmark][result] = count
    for run in runs.values():
        own = [(r, b) for s, r, b in marks if s == run["schema"] and r in (None, run["run_id"])]
        run["superseded"] = any(r is not None and b is None for r, b in own)
        run["superseded_benchmarks"] = {b for _, b in own if b is not None}
    return list(runs.values())


def run_metrics(run: dict) -> dict[str, float]:
    """Pass rate and counts per benchmark, over the headline three and over all current benchmarks; a superseded
    benchmark is logged under benchmark/superseded/ and left out of the totals."""
    metrics, totals = {}, {"headline": defaultdict(int), "all": defaultdict(int)}
    for benchmark, counts in run["counts"].items():
        old = benchmark in run["superseded_benchmarks"]
        prefix = f"benchmark/superseded/{benchmark}" if old else f"benchmark/{benchmark}"
        metrics |= _outcome_metrics(prefix, counts)
        if not old:
            for result, count in counts.items():
                totals["all"][result] += count
                if benchmark in HEADLINE:
                    totals["headline"][result] += count
    for name, counts in totals.items():
        if counts:
            metrics |= _outcome_metrics(f"benchmark/{name}", counts)
    return metrics


def _outcome_metrics(prefix: str, counts: dict[str, int]) -> dict[str, float]:
    passed, failed, unverified = (counts.get(k, 0) for k in ("passed", "failed", "unverified"))
    return {
        f"{prefix}/pass_rate": passed / (passed + failed) if passed + failed else 0.0,
        f"{prefix}/num_passed": passed,
        f"{prefix}/num_failed": failed,
        f"{prefix}/num_unverified": unverified,
    }


def publish(con: duckdb.DuckDBPyConnection, client: MlflowClient) -> int:
    """Create or update one MLflow run per graded run; returns how many were written."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    existing = {
        r.data.tags["bench.run_id"]: r.info.run_id
        for r in client.search_runs([experiment_id], "tags.`bench.kind` = 'benchmark'", max_results=1000)
    }
    runs = run_scores(con)
    for run in runs:
        family, stage = model_family(run["model"]), RESULT_SCHEMAS[run["schema"]]
        status = "superseded" if run["superseded"] else "current"
        name = f"{'superseded/' if run['superseded'] else ''}bench/{family}/{stage}/{run['run_id']}"
        key = f"{run['schema']}.{run['run_id']}"
        mlflow_id = existing.get(key) or client.create_run(experiment_id, run_name=name).info.run_id
        tags = {
            "mlflow.runName": name,
            "bench.kind": "benchmark",
            "bench.run_id": key,
            "bench.model": family,
            "bench.stage": stage,
            "bench.status": status,
            "bench.model_name": run["model"],
        }
        for tag, value in tags.items():
            client.set_tag(mlflow_id, tag, value)
        for metric, value in run_metrics(run).items():
            client.log_metric(mlflow_id, metric, float(value), step=0)
        client.set_terminated(mlflow_id)
    return len(runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--mlflow", default=DEFAULT_MLFLOW)
    commands = parser.add_subparsers(dest="command")
    supersede = commands.add_parser("supersede")
    supersede.add_argument("schema", choices=sorted(RESULT_SCHEMAS))
    supersede.add_argument("run_id", nargs="?")
    supersede.add_argument("--all-runs", action="store_true")
    supersede.add_argument("--benchmark")
    supersede.add_argument("--reason", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "supersede":
        if bool(args.run_id) == args.all_runs:
            parser.error("give a run_id or --all-runs, not both")
        if args.all_runs and not args.benchmark:
            parser.error("--all-runs needs --benchmark")
        with duckdb.connect(str(args.db)) as con:
            mark_superseded(con, args.schema, args.run_id, args.benchmark, args.reason)
        return
    with duckdb.connect(str(args.db), read_only=True) as con:
        count = publish(con, MlflowClient(args.mlflow))
    logger.info("%d benchmark runs in MLflow experiment %s", count, EXPERIMENT)


if __name__ == "__main__":
    main()
