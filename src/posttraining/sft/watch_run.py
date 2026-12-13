"""Follow one SFT run on HF Jobs into a local MLflow dashboard: mirror the training metrics the job publishes to the
bucket, and score the base model (step 0) and each published checkpoint on the SFT test rows.

Run: python -m src.posttraining.sft.watch_run --model gemma --run-name formulation --test <export>/test_sft.jsonl
View: mlflow ui --backend-store-uri sqlite:///$HOME/formulation-data/mlflow/mlflow.db
"""

import argparse
import json
import logging
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import yaml
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

from src.data.store import data_root
from src.posttraining.sft.hf_jobs import (
    bucket_uri,
    job_stage,
    latest_job_stage,
    launch_generation,
    run_hf,
    sync_code,
)
from src.posttraining.sft.sft_job import (
    CHECKPOINT_DONE,
    CONFIG_DIR,
    CONFIGS,
    MLFLOW_EXPERIMENT,
    MLFLOW_VOLUME_DIR,
    VOLUME_ROOT,
)
from src.posttraining.sft.test_scores import common_failures, grade_all, summarize

logger = logging.getLogger(__name__)

HOME = data_root() / "mlflow"
POLL_SECONDS = 120
BATCH = 1000
# Gemma's generation prompt must end where Halo SFT's rendered model turn does: no empty thought block.
GENERATE_FLAGS = {"gemma": ["--no-empty-thought"], "nemotron": []}
JOB_FAILED = {"ERROR", "CANCELED", "DELETED"}
JOB_ENDED = {"COMPLETED", *JOB_FAILED}


def _find_run(client: MlflowClient, run_name: str):
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        return None
    runs = client.search_runs(
        [experiment.experiment_id], f"tags.mlflow.runName = '{run_name}'", order_by=["attributes.start_time DESC"]
    )
    return runs[0] if runs else None


def dashboard_run(client: MlflowClient, run_name: str) -> str:
    """The dashboard's run of this name, created when missing."""
    if run := _find_run(client, run_name):
        return run.info.run_id
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(MLFLOW_EXPERIMENT)
    return client.create_run(experiment_id, run_name=run_name).info.run_id


def mirror(source: MlflowClient, dashboard: MlflowClient, run_name: str) -> str | None:
    """Copy the run's params and new metric points from the snapshot into the dashboard; returns its status."""
    run = _find_run(source, run_name)
    if run is None:
        return None
    run_id = dashboard_run(dashboard, run_name)
    have = dashboard.get_run(run_id).data
    params = [Param(k, v) for k, v in run.data.params.items() if k not in have.params]
    for start in range(0, len(params), 100):
        dashboard.log_batch(run_id, params=params[start : start + 100])
    new = []
    for key in run.data.metrics:
        seen = (
            {(m.step, m.timestamp) for m in dashboard.get_metric_history(run_id, key)}
            if key in have.metrics
            else set()
        )
        new += [m for m in source.get_metric_history(run.info.run_id, key) if (m.step, m.timestamp) not in seen]
    for start in range(0, len(new), BATCH):
        dashboard.log_batch(run_id, metrics=new[start : start + BATCH])
    return run.info.status


def published_checkpoints(listing: str, run_dir: str) -> list[int]:
    """Steps of the checkpoints whose trainer_state.json, copied last, is in a recursive bucket listing."""
    prefix, suffix = f"checkpoints/{run_dir}/checkpoint-", f"/{CHECKPOINT_DONE}"
    paths = (line.split()[-1] for line in listing.splitlines() if line.strip())
    return sorted(int(p[len(prefix) : -len(suffix)]) for p in paths if p.startswith(prefix) and p.endswith(suffix))


def log_scores(dashboard: MlflowClient, run_name: str, step: int, metrics: dict[str, float]) -> None:
    run_id = dashboard_run(dashboard, run_name)
    now = int(time.time() * 1000)
    dashboard.log_batch(run_id, metrics=[Metric(k, float(v), now, step) for k, v in metrics.items()])


class Watcher:
    """One run's mirroring and scoring; the scoring jobs started survive a restart in <run dir>.jobs.json."""

    def __init__(
        self, family: str, run_name: str, test_path: Path, workers: int, min_step: int, thinking: bool = False
    ) -> None:
        self.family, self.run_dir, self.workers, self.min_step = family, f"{family}-{run_name}", workers, min_step
        self.flags = ["--thinking"] if thinking else GENERATE_FLAGS[family]
        self.rows = [json.loads(line) for line in test_path.read_text().splitlines()]
        HOME.mkdir(parents=True, exist_ok=True)
        self.dashboard = MlflowClient(f"sqlite:///{HOME / 'mlflow.db'}")
        self.state_path = HOME / f"{self.run_dir}.jobs.json"
        self.jobs = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        config = yaml.safe_load((CONFIG_DIR / CONFIGS[family]).read_text())
        self.base_model = config["model_name_or_path"]

    def _save(self) -> None:
        self.state_path.write_text(json.dumps(self.jobs, indent=1))

    def start_scoring(self, step: int) -> None:
        """Upload the test prompts and start the answer job for the base model (step 0) or a checkpoint."""
        label = "base" if step == 0 else f"step-{step}"
        local = HOME / self.run_dir / label
        local.mkdir(parents=True, exist_ok=True)
        prompts = local / "prompts.jsonl"
        prompts.write_text(
            "".join(json.dumps({"sample_id": r["sample_id"], "messages": r["prompt"][:2]}) + "\n" for r in self.rows)
        )
        remote = f"eval/{self.run_dir}/{label}"
        run_hf("buckets", "cp", str(prompts), bucket_uri(f"{remote}/prompts.jsonl"))
        model = self.base_model if step == 0 else f"{VOLUME_ROOT}/checkpoints/{self.run_dir}/checkpoint-{step}"
        job = launch_generation(
            f"answers-{self.run_dir}-{label}",
            model,
            f"{VOLUME_ROOT}/{remote}/prompts.jsonl",
            f"{VOLUME_ROOT}/{remote}/answers.jsonl",
            self.flags,
        )
        self.jobs[str(step)] = {"job": job, "label": label, "scored": False}
        self._save()
        logger.info("started answer job %s for %s", job, label)

    def finish_scoring(self, step: int) -> bool:
        """Grade and log a finished answer job; False while it is still running, raises when it failed."""
        entry = self.jobs[str(step)]
        stage = job_stage(entry["job"])
        if stage in JOB_FAILED:
            raise RuntimeError(f"answer job {entry['job']} for {entry['label']} ended {stage}; see hf jobs logs")
        if stage != "COMPLETED":
            return False
        local = HOME / self.run_dir / entry["label"]
        answers_path = local / "answers.jsonl"
        if not answers_path.exists():
            run_hf(
                "buckets", "cp", bucket_uri(f"eval/{self.run_dir}/{entry['label']}/answers.jsonl"), str(answers_path)
            )
        self.grade(step)
        entry["scored"] = True
        self._save()
        return True

    def grade(self, step: int) -> None:
        """Grade the step's downloaded answers, write its verdicts and log its scores at that step."""
        label = self.jobs[str(step)]["label"]
        local = HOME / self.run_dir / label
        answers = {a["sample_id"]: a for a in map(json.loads, (local / "answers.jsonl").read_text().splitlines())}
        verdicts = grade_all(self.rows, answers, self.workers)
        (local / "verdicts.jsonl").write_text("".join(json.dumps(asdict(v)) + "\n" for v in verdicts))
        metrics = summarize(verdicts)
        log_scores(self.dashboard, self.run_dir, step, metrics)
        logger.info(
            "%s: %d/%d passed, %d with values passed by name; commonest failures %s",
            label,
            metrics["test/num_passed"],
            len(self.rows),
            metrics["test/num_passed_with_values"],
            common_failures(verdicts, 5),
        )

    def score_base(self) -> None:
        """Score only the base model, for a run with no training job."""
        sync_code()
        if "0" not in self.jobs:
            self.start_scoring(0)
        while not self.finish_scoring(0):
            time.sleep(POLL_SECONDS)

    def mirror_training(self) -> str | None:
        snapshot = HOME / "snapshots" / f"{self.run_dir}.db"
        snapshot.parent.mkdir(exist_ok=True)
        try:
            run_hf("buckets", "cp", bucket_uri(f"{MLFLOW_VOLUME_DIR}/{self.run_dir}.db"), str(snapshot))
        except subprocess.CalledProcessError:
            logger.info("no metrics snapshot yet")
            return None
        return mirror(MlflowClient(f"sqlite:///{snapshot}"), self.dashboard, self.run_dir)

    def checkpoints(self) -> list[int]:
        try:
            listing = run_hf("buckets", "list", f"{bucket_uri(f'checkpoints/{self.run_dir}')}", "-R")
        except subprocess.CalledProcessError:
            return []
        return [step for step in published_checkpoints(listing, self.run_dir) if step >= self.min_step]

    def watch(self, base: bool) -> None:
        sync_code()
        if base and "0" not in self.jobs:
            self.start_scoring(0)
        while True:
            self.mirror_training()
            # The job uploads its last checkpoint after training ends, so only the job's own end settles the run.
            training = latest_job_stage(f"sft-{self.run_dir}")
            for step in self.checkpoints():
                if str(step) not in self.jobs:
                    self.start_scoring(step)
            for step, entry in list(self.jobs.items()):
                if not entry["scored"]:
                    self.finish_scoring(int(step))
            settled = all(e["scored"] for e in self.jobs.values())
            if training in JOB_ENDED and settled and all(str(s) in self.jobs for s in self.checkpoints()):
                logger.info("training job sft-%s ended %s; every published checkpoint scored", self.run_dir, training)
                return
            time.sleep(POLL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--run-name", default="formulation")
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--no-base", action="store_true", help="skip scoring the base model at step 0")
    parser.add_argument("--min-step", type=int, default=1, help="score only checkpoints at or after this step")
    parser.add_argument("--regrade", action="store_true", help="grade every scored step's answers again, then exit")
    parser.add_argument("--base-only", action="store_true", help="score the base model alone, then exit")
    parser.add_argument("--thinking", action="store_true", help="generate sampled, with the thought block on")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    watcher = Watcher(args.model, args.run_name, args.test, args.workers, args.min_step, args.thinking)
    if args.base_only:
        watcher.score_base()
    elif args.regrade:
        for step, entry in watcher.jobs.items():
            if entry["scored"]:
                watcher.grade(int(step))
    else:
        watcher.watch(not args.no_base)


if __name__ == "__main__":
    main()
