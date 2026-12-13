"""HF Jobs for the formulation SFT: the private bucket mounted at VOLUME_ROOT, the code synced into
it, SFT on 8 H200s in Halo's Hopper image, and vLLM answers on one H200.

Run: python -m src.posttraining.sft.hf_jobs --model gemma [--run-name formulation] [--settings "k=v,..."]
     [--dataset-dir <build_sft_dataset output>]
"""

import argparse
import json
import logging
import os
import subprocess
from pathlib import Path

from src.data.store import data_root
from src.posttraining.sft.sft_job import CONFIGS, DATASET_VOLUME_PATH, VOLUME_ROOT, job_env, parse_settings

logger = logging.getLogger(__name__)

BUCKET = "mkhi238/halo-runs"
# A private Space built FROM public.ecr.aws/whitecircle/halo:hopper-1.3.0: ECR Public refuses HF Jobs' anonymous
# pulls of the image with 429 "Data limit exceeded".
HALO_IMAGE = "hf.co/spaces/mkhi238/halo-hopper"
VLLM_IMAGE = "vllm/vllm-openai:v0.32.0"
TRAIN_FLAVOR = "h200x8"
GENERATE_FLAVOR = "h200"
SCRATCH = "/scratch"
CODE_DIR = "code"
REPO_ROOT = Path(__file__).resolve().parents[3]


def bucket_uri(path: str) -> str:
    return f"hf://buckets/{BUCKET}/{path}"


def run_hf(*args: str) -> str:
    """Run the hf CLI with its xet cache and temp files on the data volume; returns its stdout."""
    cache = data_root() / "tmp" / "xet"
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"HF_XET_CACHE": str(cache), "TMPDIR": str(cache.parent)}
    return subprocess.run(["hf", *args], check=True, capture_output=True, text=True, env=env).stdout


def sync_code() -> None:
    """Mirror the repo's src package into the bucket, so a job runs the code as it is now."""
    run_hf(
        "buckets",
        "sync",
        f"{REPO_ROOT / 'src'}/",
        bucket_uri(f"{CODE_DIR}/src/"),
        "--delete",
        "--exclude",
        "*__pycache__*",
    )


def run_job(name: str, flavor: str, image: str, script: str, env: dict[str, str], timeout: str) -> str:
    """Start a detached job running a bash script from the synced code; returns its id."""
    command = ["jobs", "run", "--detach", "--flavor", flavor, "--timeout", timeout, "--name", name, "-s", "HF_TOKEN"]
    command += ["-v", f"hf://buckets/{BUCKET}:{VOLUME_ROOT}"]
    command += [arg for key, value in env.items() for arg in ("-e", f"{key}={value}")]
    return job_id(run_hf(*command, image, "bash", f"{VOLUME_ROOT}/{CODE_DIR}/{script}"))


def job_id(output: str) -> str:
    """The job id in `hf jobs run --detach` output, a line of key=value fields: id=... name=... url=..."""
    fields = dict(field.split("=", 1) for field in output.split() if "=" in field)
    if "id" not in fields:
        raise ValueError(f"no job id in hf jobs output: {output[:200]!r}")
    return f"{fields['url'].split('/jobs/')[1].split('/')[0]}/{fields['id']}" if "url" in fields else fields["id"]


def job_stage(job_id: str) -> str:
    """The job's stage: SCHEDULING, RUNNING, COMPLETED, ERROR, CANCELED or DELETED."""
    return json.loads(run_hf("jobs", "inspect", "--format", "json", job_id))[0]["status"]["stage"]


def latest_job_stage(name: str) -> str | None:
    """The stage of the most recent job with this name (`hf jobs ps` gives it as a string), or None when there is none."""
    jobs = [
        j
        for j in json.loads(run_hf("jobs", "ps", "-a", "--format", "json"))
        if (j.get("labels") or {}).get("name") == name
    ]
    return max(jobs, key=lambda j: j["created_at"])["status"] if jobs else None


def launch_training(model: str, run_name: str, settings: str, timeout: str) -> str:
    parse_settings(settings)
    sync_code()
    env = job_env(SCRATCH) | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "SFT_MODEL": model,
        "SFT_RUN_NAME": run_name,
        "SFT_SETTINGS": settings,
        "SFT_BUCKET": BUCKET,
    }
    return run_job(
        f"sft-{model}-{run_name}", TRAIN_FLAVOR, HALO_IMAGE, "src/posttraining/sft/hf_train.sh", env, timeout
    )


def launch_generation(name: str, model: str, prompts: str, out: str, flags: list[str], timeout: str = "2h") -> str:
    """Answer a prompt file in the bucket; model is a hub id or a checkpoint directory under the mount."""
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": "/tmp/hf",
        "EVAL_MODEL": model,
        "EVAL_PROMPTS": prompts,
        "EVAL_OUT": out,
        "EVAL_FLAGS": " ".join(flags),
    }
    return run_job(name, GENERATE_FLAVOR, VLLM_IMAGE, "src/eval/hf_generate.sh", env, timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--run-name", default="formulation")
    parser.add_argument("--settings", default="")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--timeout", default="4h")
    args = parser.parse_args()
    if args.dataset_dir:
        run_hf("buckets", "sync", f"{args.dataset_dir}/", bucket_uri(f"{DATASET_VOLUME_PATH}/"), "--delete")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("training job %s", launch_training(args.model, args.run_name, args.settings, args.timeout))


if __name__ == "__main__":
    main()
