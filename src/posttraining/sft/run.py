"""Modal launcher for full SFT of Gemma 4 or Nemotron on the formulation dataset.

Run: modal run src/posttraining/sft/run.py --model gemma --dataset-dir <build_sft_dataset output>
     [--run-name lr5e-6] [--settings "learning_rate=5e-6,weight_decay=0.05,max_steps=50"]
"""

import os
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
WHITEHALO = "whitehalo==1.3.0"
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
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' '{WHITEHALO}'")
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(CONFIG_DIR, "/configs", ignore=["**/*.py", "**/__pycache__"])
)
with image.imports():
    import whitehalo as wh

Scalar = bool | int | float | str


def _scalar(text: str) -> Scalar:
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_settings(text: str) -> list[tuple[str, Scalar]]:
    """Parse "key=value,key=value" into typed config overrides."""
    settings = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"--settings expects key=value pairs, got {item!r}")
        settings.append((key.strip(), _scalar(value.strip())))
    return settings


@app.function(
    image=image,
    gpu=f"B200:{GPUS}",
    volumes={VOLUME_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=12 * 3600,
)
def train(model: str, run_name: str, settings: list[tuple[str, Scalar]], hub_model_id: str) -> int:
    """Run Halo's SFT through whitehalo on one node, into checkpoints/<model>-<run_name>, and commit the Volume."""
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path(VOLUME_ROOT) / subdir).mkdir(parents=True, exist_ok=True)
    overrides = [wh.override("output_dir", f"{VOLUME_ROOT}/checkpoints/{model}-{run_name}")]
    overrides += [wh.override(key, value) for key, value in settings]
    if hub_model_id:
        overrides += [wh.override("push_to_hub", True), wh.override("hub_model_id", hub_model_id)]
    os.chdir("/workspace")
    result = wh.sft(wh.config_file(Path(f"/configs/{CONFIGS[model]}")), nproc=GPUS, overrides=overrides)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(
    model: str, dataset_dir: str = "", run_name: str = "formulation", settings: str = "", hub_model_id: str = ""
) -> None:
    if model not in CONFIGS:
        raise SystemExit(f"--model must be one of {sorted(CONFIGS)}")
    overrides = parse_settings(settings)
    if dataset_dir:
        with volume.batch_upload(force=True) as batch:
            batch.put_directory(dataset_dir, DATASET_VOLUME_PATH)
    returncode = train.remote(model, run_name, overrides, hub_model_id)
    if returncode != 0:
        raise SystemExit(returncode)
