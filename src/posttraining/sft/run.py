"""Modal launcher for full SFT of Gemma 4 or Nemotron on the formulation dataset.

Run: modal run src/posttraining/sft/run.py --model gemma --dataset-dir <build_sft_dataset output> [--max-steps 50]
"""

import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
GPUS = 8
VOLUME_ROOT = "/mnt/halo"
DATASET_VOLUME_PATH = "data/sft"
CONFIG_DIR = Path(__file__).parent
CONFIGS = {
    "gemma": "gemma/gemma4-26b-a4b-formulation.yaml",
    "nemotron": "nemotron/nemotron-3.5-lightning-formulation.yaml",
}

app = modal.App("formulation-sft")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": VOLUME_ROOT,
        }
    )
    .add_local_dir(CONFIG_DIR, "/configs", ignore=["**/*.py", "**/__pycache__"])
)


@app.function(
    image=image,
    gpu=f"B200:{GPUS}",
    volumes={VOLUME_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=12 * 3600,
)
def train(model: str, max_steps: int, hub_model_id: str) -> int:
    """Run Halo's SFT script under torchrun on one node and commit the Volume."""
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path(VOLUME_ROOT) / subdir).mkdir(parents=True, exist_ok=True)
    command = [
        "torchrun",
        f"--nproc_per_node={GPUS}",
        "scripts/training/sft.py",
        f"/configs/{CONFIGS[model]}",
        f"--output_dir={VOLUME_ROOT}/checkpoints/{model}-formulation",
    ]
    if max_steps:
        command.append(f"--max_steps={max_steps}")
    if hub_model_id:
        command += ["--push_to_hub=true", f"--hub_model_id={hub_model_id}"]
    result = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(model: str, dataset_dir: str = "", max_steps: int = 0, hub_model_id: str = "") -> None:
    if model not in CONFIGS:
        raise SystemExit(f"--model must be one of {sorted(CONFIGS)}")
    if dataset_dir:
        with volume.batch_upload(force=True) as batch:
            batch.put_directory(dataset_dir, DATASET_VOLUME_PATH)
    returncode = train.remote(model, max_steps, hub_model_id)
    if returncode != 0:
        raise SystemExit(returncode)
