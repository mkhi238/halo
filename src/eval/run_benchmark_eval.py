"""Wait for SFT HF jobs, mirror training MLflow logs, run 1,383-row benchmark evals, grade, import, and refresh MLflow.

Run: python -m src.eval.run_benchmark_eval --run-name formulation-v3 --gemma-job <id> --nemotron-job <id>
"""

import argparse
import logging
import subprocess
import time
from pathlib import Path

import duckdb
from mlflow.tracking import MlflowClient

from src.data.store import data_root
from src.eval.benchmark_dashboard import DEFAULT_DB, DEFAULT_MLFLOW, publish
from src.eval.results import load_results
from src.eval.score_benchmarks import run_eval
from src.posttraining.sft.hf_jobs import bucket_uri, job_stage, launch_generation, run_hf, sync_code
from src.posttraining.sft.sft_job import MLFLOW_VOLUME_DIR, VOLUME_ROOT
from src.posttraining.sft.watch_run import GENERATE_FLAGS, JOB_ENDED, JOB_FAILED, mirror, published_checkpoints

logger = logging.getLogger(__name__)

POLL_SECONDS = 60
BENCH_PROMPTS_REMOTE = "eval/benchmarks/public-benchmarks-optimind/prompts.jsonl"


def mirror_training_mlflow(run_dir: str, dashboard: MlflowClient) -> None:
    """Pull the job's MLflow sqlite snapshot from the bucket and mirror it into the local dashboard."""
    local_dir = data_root() / "mlflow" / "snapshots"
    local_dir.mkdir(parents=True, exist_ok=True)
    snap = local_dir / f"{run_dir}.db"
    remote = bucket_uri(f"{MLFLOW_VOLUME_DIR}/{run_dir}.db")
    try:
        run_hf("buckets", "cp", remote, str(snap))
    except subprocess.CalledProcessError:
        logger.warning("no MLflow snapshot at %s yet", remote)
        return
    status = mirror(MlflowClient(f"sqlite:///{snap}"), dashboard, run_dir)
    logger.info("mirrored %s training MLflow (status=%s)", run_dir, status)


def latest_checkpoint(run_dir: str) -> int:
    """Highest completed checkpoint step published in the bucket for this training run."""
    listing = run_hf("buckets", "ls", bucket_uri(f"checkpoints/{run_dir}"), "--recursive")
    steps = published_checkpoints(listing, run_dir)
    if not steps:
        raise RuntimeError(f"no completed checkpoints found for {run_dir}")
    return steps[-1]


def ensure_prompts_uploaded(prompts_local: Path) -> None:
    """Upload the 1,383-row benchmark prompts file to the bucket."""
    run_hf("buckets", "cp", str(prompts_local), bucket_uri(BENCH_PROMPTS_REMOTE))


def start_eval_job(family: str, run_name: str, step: int) -> tuple[str, str, str]:
    """Launch benchmark inference on HF for one checkpoint; returns (eval_job_id, job_name, remote_out)."""
    run_dir = f"{family}-{run_name}"
    model_path = f"{VOLUME_ROOT}/checkpoints/{run_dir}/checkpoint-{step}"
    remote_out = f"eval/benchmarks/{run_dir}/step-{step}/answers.jsonl"
    job_name = f"bench-{run_dir}-step-{step}"
    eval_job = launch_generation(
        job_name,
        model_path,
        f"{VOLUME_ROOT}/{BENCH_PROMPTS_REMOTE}",
        f"{VOLUME_ROOT}/{remote_out}",
        GENERATE_FLAGS[family],
        timeout="2h",
    )
    logger.info("launched %s -> %s", job_name, eval_job)
    return eval_job, job_name, remote_out


def grade_and_publish(
    family: str,
    run_name: str,
    step: int,
    remote_out: str,
    eval_data: Path,
    db_path: Path,
    dashboard: MlflowClient,
) -> tuple[str, dict[str, dict[str, int]]]:
    """Download answers, grade locally, import into DuckDB, and refresh MLflow."""
    run_dir = f"{family}-{run_name}"
    local_run_dir = data_root() / "exports" / "public-benchmarks-optimind" / "runs" / f"{run_dir}-step-{step}"
    local_run_dir.mkdir(parents=True, exist_ok=True)
    answers_path = local_run_dir / "answers.jsonl"
    results_path = local_run_dir / "results.jsonl"
    run_hf("buckets", "cp", bucket_uri(remote_out), str(answers_path))
    logger.info("grading %s -> %s", answers_path, results_path)
    summary = run_eval(eval_data, answers_path, results_path, None)
    logger.info("%s-step-%d summary: %s", run_dir, step, summary)

    duckdb_run_id = f"sft-{run_dir}-step-{step}"
    with duckdb.connect(str(db_path)) as con:
        stored = load_results(con, duckdb_run_id, duckdb_run_id, "milp", results_path, answers_path, "sft")
        logger.info("imported %d rows into sft.milp as %s", stored, duckdb_run_id)
    with duckdb.connect(str(db_path), read_only=True) as con:
        count = publish(con, dashboard)
        logger.info("refreshed MLflow dashboard (%d benchmark runs)", count)
    return duckdb_run_id, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--gemma-job")
    parser.add_argument("--nemotron-job")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--mlflow", default=DEFAULT_MLFLOW)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    bench_dir = data_root() / "exports" / "public-benchmarks-optimind"
    prompts_local = bench_dir / "prompts.jsonl"
    eval_data = bench_dir / "eval_data.jsonl"
    dashboard = MlflowClient(args.mlflow)

    training: dict[str, str] = {}
    if args.gemma_job:
        training["gemma"] = args.gemma_job
    if args.nemotron_job:
        training["nemotron"] = args.nemotron_job
    if not training:
        raise ValueError("pass at least one of --gemma-job or --nemotron-job")

    sync_code()
    ensure_prompts_uploaded(prompts_local)

    eval_jobs: dict[str, tuple[int, str, str, str]] = {}
    while training or eval_jobs:
        for family in list(training):
            jid = training[family]
            stage = job_stage(jid)
            logger.info("train %s-%s (%s): %s", family, args.run_name, jid, stage)
            if stage in JOB_ENDED:
                if stage in JOB_FAILED:
                    raise RuntimeError(f"training job {family}-{args.run_name} ({jid}) failed with stage {stage}")
                run_dir = f"{family}-{args.run_name}"
                mirror_training_mlflow(run_dir, dashboard)
                step = latest_checkpoint(run_dir)
                logger.info("%s completed at checkpoint-%d", run_dir, step)
                eval_job, job_name, remote_out = start_eval_job(family, args.run_name, step)
                eval_jobs[family] = (step, eval_job, job_name, remote_out)
                del training[family]

        for family in list(eval_jobs):
            step, eval_job, job_name, remote_out = eval_jobs[family]
            stage = job_stage(eval_job)
            logger.info("eval %s (%s): %s", job_name, eval_job, stage)
            if stage in JOB_ENDED:
                if stage in JOB_FAILED:
                    raise RuntimeError(f"eval job {job_name} ({eval_job}) failed with stage {stage}")
                grade_and_publish(family, args.run_name, step, remote_out, eval_data, args.db, dashboard)
                del eval_jobs[family]

        if training or eval_jobs:
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
