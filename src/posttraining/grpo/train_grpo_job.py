"""The Offline GRPO job running inside Halo's Hopper container on HF Jobs: stages the starting SFT checkpoint and
GRPO dataset onto local scratch, launches `whitehalo launch grpo/offline`, and publishes MLflow snapshots and
finished checkpoints back to the HF bucket.

Run inside the job (environment from sft_job.job_env, GRPO_* set): python -m src.posttraining.grpo.train_grpo_job
"""

import argparse
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

import yaml

from src.posttraining.sft.sft_job import (
    GPUS,
    SNAPSHOT_SECONDS,
    BucketStore,
    Scalar,
    parse_settings,
    publish_checkpoints,
    publish_snapshot,
)

logger = logging.getLogger(__name__)

GRPO_CONFIG_DIR = Path(__file__).parent
GRPO_CONFIGS = {
    "gemma": "gemma/gemma4-26b-a4b-offline-grpo.yaml",
    "nemotron": "nemotron/nemotron-3.5-lightning-offline-grpo.yaml",
}


def _every_interval(stop: threading.Event, errors: list[BaseException], step: Callable[[], None]) -> None:
    """Run step each interval until stopped; keep any failure for the end so training is not interrupted."""
    while not stop.wait(SNAPSHOT_SECONDS):
        try:
            step()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
            logger.exception("publishing failed; the job will fail at the end")
            errors.append(error)
            return


def resolve_config(
    base_config: Path,
    model_path: str,
    dataset_path: str,
    output_dir: Path,
    run_name: str,
    settings: list[tuple[str, Scalar]],
) -> dict:
    """Merge runtime paths and key=value overrides onto a base Offline GRPO YAML config."""
    config = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    config["model_name_or_path"] = model_path
    config["dataset"] = [dataset_path]
    config["output_dir"] = str(output_dir)
    config["run_name"] = run_name
    for key, value in settings:
        config[key] = value
    return config


def _stage_local(source: str, target: Path) -> str:
    src_path = Path(source)
    if not src_path.exists():
        return source
    if target.exists():
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    if src_path.is_dir():
        shutil.copytree(src_path, target)
    else:
        shutil.copy2(src_path, target)
    return str(target)


def train_grpo(
    base_config: Path,
    gpus: int,
    run_dir: str,
    init_model: str,
    dataset_file: str,
    settings: list[tuple[str, Scalar]],
    store: BucketStore,
) -> int:
    """Run Offline GRPO into scratch/checkpoints/<run_dir> and publish every checkpoint to the bucket."""
    scratch = Path(os.environ["HALO_DATA_ROOT"])
    for subdir in ("hf/datasets", "tmp", "checkpoints", "grpo_data"):
        (scratch / subdir).mkdir(parents=True, exist_ok=True)
    local_model = _stage_local(init_model, scratch / "init_model")
    local_dataset = _stage_local(dataset_file, scratch / "grpo_data" / Path(dataset_file).name)
    resolved = resolve_config(
        base_config,
        model_path=local_model,
        dataset_path=local_dataset,
        output_dir=scratch / "checkpoints" / run_dir,
        run_name=run_dir,
        settings=settings,
    )
    config_path = scratch / f"{run_dir}-config.yaml"
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    published: set[str] = set()
    stop, errors = threading.Event(), []
    threads = [
        threading.Thread(target=_every_interval, args=(stop, errors, step), daemon=True)
        for step in (
            lambda: publish_snapshot(scratch, run_dir, store),
            lambda: publish_checkpoints(scratch, run_dir, published, store),
        )
    ]
    for thread in threads:
        thread.start()
    os.chdir("/workspace")
    try:
        result = subprocess.run(
            ["torchrun", f"--nproc_per_node={gpus}", "scripts/training/grpo/offline.py", str(config_path)],
            check=False,
        )
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    publish_snapshot(scratch, run_dir, store)
    publish_checkpoints(scratch, run_dir, published, store)
    if errors:
        raise RuntimeError(f"publishing failed during GRPO training: {errors[0]!r}") from errors[0]
    logger.info("published and verified: %s", sorted(published))
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(GRPO_CONFIGS))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--init-model", required=True, help="Hub ID or mounted SFT checkpoint directory")
    parser.add_argument("--dataset", required=True, help="Mounted offline_grpo.jsonl path")
    parser.add_argument("--settings", default="")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    store = BucketStore(os.environ["SFT_BUCKET"], Path(os.environ["HALO_DATA_ROOT"]))
    run_dir = f"{args.model}-{args.run_name}"
    raise SystemExit(
        train_grpo(
            GRPO_CONFIG_DIR / GRPO_CONFIGS[args.model],
            GPUS,
            run_dir,
            args.init_model,
            args.dataset,
            parse_settings(args.settings),
            store,
        )
    )


if __name__ == "__main__":
    main()
