"""HF Jobs launcher for Offline GRPO: syncs code and the scored `offline_grpo.jsonl` directory to the bucket,
then launches Halo's Offline GRPO on 8 H200s from an SFT checkpoint in the mounted bucket.

Run: python -m src.posttraining.grpo.hf_grpo --model gemma --run-name formulation-grpo-v3 \
     --init-model /mnt/halo/checkpoints/gemma-formulation-v3/checkpoint-50 \
     --dataset-dir ~/formulation-data/exports/grpo-gemma-v3 [--settings "kl_beta=0.05"]
"""

import argparse
import logging
from pathlib import Path

from src.posttraining.grpo.build_grpo_dataset import DATASET_FILE
from src.posttraining.grpo.train_grpo_job import GRPO_CONFIGS
from src.posttraining.sft.hf_jobs import (
    BUCKET,
    HALO_IMAGE,
    SCRATCH,
    TRAIN_FLAVOR,
    bucket_uri,
    run_hf,
    run_job,
    sync_code,
)
from src.posttraining.sft.sft_job import VOLUME_ROOT, job_env, parse_settings

logger = logging.getLogger(__name__)

GRPO_DATA_PREFIX = "data/grpo"


def grpo_job_env(
    model: str, run_name: str, init_model: str, dataset_remote_file: str, settings: str
) -> dict[str, str]:
    """Environment passed into the HF Jobs container running `src/posttraining/grpo/hf_grpo.sh`."""
    parse_settings(settings)
    return job_env(SCRATCH) | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "SFT_BUCKET": BUCKET,
        "GRPO_MODEL": model,
        "GRPO_RUN_NAME": run_name,
        "GRPO_INIT_MODEL": init_model,
        "GRPO_DATASET": f"{VOLUME_ROOT}/{dataset_remote_file}",
        "GRPO_SETTINGS": settings,
    }


def launch_grpo(
    model: str,
    run_name: str,
    init_model: str,
    dataset_dir: Path | None,
    settings: str = "",
    timeout: str = "4h",
) -> str:
    """Sync code (and optional dataset directory) to the bucket and submit the detached 8x H200 GRPO job."""
    remote_dir = f"{GRPO_DATA_PREFIX}/{model}-{run_name}"
    if dataset_dir is not None:
        if not (dataset_dir / DATASET_FILE).is_file():
            raise FileNotFoundError(f"expected {DATASET_FILE} inside {dataset_dir}")
        run_hf("buckets", "sync", f"{dataset_dir}/", bucket_uri(f"{remote_dir}/"), "--delete")
    sync_code()
    env = grpo_job_env(model, run_name, init_model, f"{remote_dir}/{DATASET_FILE}", settings)
    return run_job(
        f"grpo-{model}-{run_name}", TRAIN_FLAVOR, HALO_IMAGE, "src/posttraining/grpo/hf_grpo.sh", env, timeout
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(GRPO_CONFIGS))
    parser.add_argument("--run-name", default="formulation-grpo")
    parser.add_argument("--init-model", required=True, help="Hub ID or mounted SFT checkpoint path under /mnt/halo")
    parser.add_argument("--dataset-dir", type=Path, help="local build_grpo_dataset output directory to sync")
    parser.add_argument("--settings", default="")
    parser.add_argument("--timeout", default="4h")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    job = launch_grpo(args.model, args.run_name, args.init_model, args.dataset_dir, args.settings, args.timeout)
    logger.info("GRPO training job %s", job)


if __name__ == "__main__":
    main()
