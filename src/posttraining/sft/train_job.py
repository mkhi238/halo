"""The SFT job itself: Halo's SFT through whitehalo on one node, writing to scratch, while one thread publishes the
MLflow snapshot every minute and another each finished checkpoint. The job ends only once every checkpoint is
published and verified, and fails if one is not.

Run inside the job (environment from sft_job.job_env, SFT_BUCKET set): python -m src.posttraining.sft.train_job
"""

import argparse
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path

import whitehalo as wh

from src.posttraining.sft.sft_job import (
    CONFIG_DIR,
    CONFIGS,
    GPUS,
    LORA_CONFIGS,
    SNAPSHOT_SECONDS,
    BucketStore,
    Scalar,
    parse_settings,
    publish_checkpoints,
    publish_snapshot,
)

logger = logging.getLogger(__name__)


def _every_interval(stop: threading.Event, errors: list[BaseException], step: Callable[[], None]) -> None:
    """Run step each interval until stopped; a failure is kept for the end, so training is not interrupted."""
    while not stop.wait(SNAPSHOT_SECONDS):
        try:
            step()
        except Exception as error:  # re-raised by train once training ends
            logger.exception("publishing failed; the job will fail at the end")
            errors.append(error)
            return


def train(config: Path, gpus: int, run_dir: str, settings: list[tuple[str, Scalar]], store: BucketStore) -> int:
    """Run the SFT into scratch/checkpoints/<run_dir>; returns its exit code once every checkpoint is published."""
    scratch = Path(os.environ["HALO_DATA_ROOT"])
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (scratch / subdir).mkdir(parents=True, exist_ok=True)
    overrides = [
        wh.override("output_dir", str(scratch / "checkpoints" / run_dir)),
        wh.override("run_name", run_dir),
    ]
    overrides += [wh.override(key, value) for key, value in settings]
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
        result = wh.sft(wh.config_file(config), nproc=gpus, overrides=overrides)
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    publish_snapshot(scratch, run_dir, store)
    publish_checkpoints(scratch, run_dir, published, store)
    if errors:
        raise RuntimeError(f"publishing failed during training: {errors[0]!r}") from errors[0]
    logger.info("published and verified: %s", sorted(published))
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--run-name", default="formulation")
    parser.add_argument("--settings", default="")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    configs, gpus, prefix = (LORA_CONFIGS, 1, f"{args.model}-lora") if args.lora else (CONFIGS, GPUS, args.model)
    store = BucketStore(os.environ["SFT_BUCKET"], Path(os.environ["HALO_DATA_ROOT"]))
    run_dir = f"{prefix}-{args.run_name}"
    raise SystemExit(train(CONFIG_DIR / configs[args.model], gpus, run_dir, parse_settings(args.settings), store))


if __name__ == "__main__":
    main()
