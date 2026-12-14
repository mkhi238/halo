"""Benchmark scores of every graded run, base (evals schema) and SFT (sft schema), mirrored into MLflow as one run each,
with superseded runs and benchmark sets kept apart.

Run: python -m src.eval.benchmark_dashboard [--db PATH] [--mlflow URI]
     python -m src.eval.benchmark_dashboard supersede <schema> (<run_id> | --all-runs) [--benchmark B] --reason TEXT
"""

import argparse
import logging
import re
from collections import defaultdict
from pathlib import Path

import duckdb
from mlflow.tracking import MlflowClient

from src.data.store import data_root, database_path

logger = logging.getLogger(__name__)

EXPERIMENT = "formulation-sft"
RESULT_SCHEMAS = {"evals": "base", "sft": "sft"}
COMBINED_HARD = ("industryor", "mamo_complex", "optmath_bench")
HEADLINE = COMBINED_HARD
MODEL_FAMILIES = ("gemma", "nemotron")
SFT_RUN_ID_RE = re.compile(r"^sft-(.+)-step-?(\d+)$")
KEY_TRAIN_PARAMS = (
    "learning_rate",
    "num_train_epochs",
    "weight_decay",
    "warmup_steps",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_length",
    "seed",
    "lr_scheduler_type",
    "expert_parallel_size",
    "use_peft",
    "model_name_or_path",
)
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
DEFAULT_DB = database_path()
DEFAULT_MLFLOW = f"sqlite:///{data_root() / 'mlflow' / 'mlflow.db'}"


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
    """Pass rate and counts per benchmark, Combined (3 Hard) micro/macro, and all-benchmark micro/macro; a superseded
    benchmark is logged under benchmark/superseded/ and left out of the totals."""
    metrics: dict[str, float] = {}
    totals = {"combined_3_hard": defaultdict(int), "all": defaultdict(int)}
    hard_rates: list[float] = []
    all_rates: list[float] = []
    for benchmark, counts in run["counts"].items():
        old = benchmark in run["superseded_benchmarks"]
        prefix = f"benchmark/superseded/{benchmark}" if old else f"benchmark/{benchmark}"
        bm = _outcome_metrics(prefix, counts)
        metrics |= bm
        if not old:
            for result, count in counts.items():
                totals["all"][result] += count
                if benchmark in COMBINED_HARD:
                    totals["combined_3_hard"][result] += count
            if counts.get("passed", 0) + counts.get("failed", 0) > 0:
                rate = bm[f"{prefix}/pass_rate"]
                all_rates.append(rate)
                if benchmark in COMBINED_HARD:
                    hard_rates.append(rate)
    if totals["combined_3_hard"]:
        metrics |= _outcome_metrics("benchmark/combined_3_hard", totals["combined_3_hard"])
        metrics |= _outcome_metrics("benchmark/headline", totals["combined_3_hard"])
    if totals["all"]:
        metrics |= _outcome_metrics("benchmark/all", totals["all"])
    if hard_rates:
        macro_hard = sum(hard_rates) / len(hard_rates)
        metrics["benchmark/macro_3_hard/pass_rate"] = macro_hard
        metrics["benchmark/macro_3_hard/accuracy"] = macro_hard
    if all_rates:
        macro_all = sum(all_rates) / len(all_rates)
        metrics["benchmark/macro_all/pass_rate"] = macro_all
        metrics["benchmark/macro_all/accuracy"] = macro_all
    return metrics


def _outcome_metrics(prefix: str, counts: dict[str, int]) -> dict[str, float]:
    passed, failed, unverified = (counts.get(k, 0) for k in ("passed", "failed", "unverified"))
    rate = passed / (passed + failed) if passed + failed else 0.0
    return {
        f"{prefix}/pass_rate": rate,
        f"{prefix}/accuracy": rate,
        f"{prefix}/num_passed": passed,
        f"{prefix}/num_failed": failed,
        f"{prefix}/num_unverified": unverified,
    }


def parse_sft_run_id(run_id: str) -> tuple[str, int] | None:
    """Parse an SFT benchmark run_id like 'sft-<train_run>-step-<N>' into (train_run, step), or None."""
    match = SFT_RUN_ID_RE.match(run_id)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def log_repro_metadata(client: MlflowClient, run_name: str, tags: dict[str, str], terminate: bool = True) -> str:
    """Attach reproducibility tags to the latest active MLflow run of run_name and optionally mark it FINISHED."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError(f"MLflow experiment {EXPERIMENT!r} does not exist")
    runs = client.search_runs(
        [experiment.experiment_id],
        f"tags.mlflow.runName = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"no active MLflow run named {run_name!r} in experiment {EXPERIMENT!r}")
    run_id = runs[0].info.run_id
    for key, value in tags.items():
        client.set_tag(run_id, key, str(value))
    if terminate:
        client.set_terminated(run_id)
    return run_id


def publish(con: duckdb.DuckDBPyConnection, client: MlflowClient) -> int:
    """Create or update one MLflow run per graded run and sync SFT metrics/params with training runs."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    all_runs = client.search_runs([experiment_id], order_by=["attributes.start_time ASC"], max_results=1000)
    existing = {
        r.data.tags["bench.run_id"]: r
        for r in all_runs
        if r.data.tags.get("bench.kind") == "benchmark" and "bench.run_id" in r.data.tags
    }
    training_runs = {
        r.info.run_name: r for r in all_runs if r.data.tags.get("bench.kind") != "benchmark" and r.info.run_name
    }
    runs = run_scores(con)
    for run in runs:
        family, stage = model_family(run["model"]), RESULT_SCHEMAS[run["schema"]]
        status = "superseded" if run["superseded"] else "current"
        name = f"{'superseded/' if run['superseded'] else ''}bench/{family}/{stage}/{run['run_id']}"
        key = f"{run['schema']}.{run['run_id']}"
        bench_run = existing.get(key)
        mlflow_id = bench_run.info.run_id if bench_run else client.create_run(experiment_id, run_name=name).info.run_id
        existing_params = set(bench_run.data.params) if bench_run else set()
        parsed = parse_sft_run_id(run["run_id"]) if stage == "sft" else None
        tags = {
            "mlflow.runName": name,
            "bench.kind": "benchmark",
            "bench.run_id": key,
            "bench.model": family,
            "bench.stage": stage,
            "bench.status": status,
            "bench.model_name": run["model"],
            "repro.duckdb_run_id": run["run_id"],
            "repro.schema": run["schema"],
            "repro.checkpoint_step": str(parsed[1]) if parsed is not None else "0",
        }
        metrics = run_metrics(run)
        if parsed is not None:
            train_name, step = parsed
            train_run = training_runs.get(train_name)
            if train_run is not None:
                tags["repro.training_run"] = train_name
                for tkey, tval in train_run.data.tags.items():
                    if tkey.startswith("repro.") and tkey not in tags:
                        tags[tkey] = tval
                for param in KEY_TRAIN_PARAMS:
                    if param in train_run.data.params and param not in existing_params:
                        client.log_param(mlflow_id, param, train_run.data.params[param])
                        existing_params.add(param)
                for metric, value in metrics.items():
                    client.log_metric(train_run.info.run_id, metric, float(value), step=step)
        for tag, value in tags.items():
            client.set_tag(mlflow_id, tag, value)
        for metric, value in metrics.items():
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
