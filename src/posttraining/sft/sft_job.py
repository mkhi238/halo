"""What the SFT launchers share with the job they start: configs, storage layout, installs, environment, and the
publishing of MLflow snapshots and finished checkpoints from the job's scratch disk to durable storage."""

import shutil
import sqlite3
import subprocess
from pathlib import Path

GPUS = 8
VOLUME_ROOT = "/mnt/halo"
DATASET_VOLUME_PATH = "data/sft"
MLFLOW_VOLUME_DIR = "mlflow"
MLFLOW_EXPERIMENT = "formulation-sft"
SNAPSHOT_SECONDS = 60
CONFIG_DIR = Path(__file__).parent
CONFIGS = {
    "gemma": "gemma/gemma4-26b-a4b-formulation.yaml",
    "nemotron": "nemotron/nemotron-3.5-lightning-formulation.yaml",
}
LORA_CONFIGS = {"gemma": "gemma/gemma4-26b-a4b-formulation-lora.yaml"}
UPLOAD_ENV = "/opt/hfhub"
INSTALL_COMMANDS = (
    "pip install -q --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'",
    # Every installed version is a constraint, so the MLflow logger cannot move a package Halo depends on.
    "pip list --format=freeze > /tmp/installed.txt && "
    "pip install -q -c /tmp/installed.txt 'mlflow-skinny==3.18.1' sqlalchemy alembic",
    # The bucket uploader gets its own environment, so its huggingface_hub never meets Halo's.
    f"python -m venv {UPLOAD_ENV} && {UPLOAD_ENV}/bin/pip install -q 'huggingface_hub==1.26.0'",
)
CHECKPOINT_DONE = "trainer_state.json"

Scalar = bool | int | float | str


def job_env(scratch: str) -> dict[str, str]:
    """The environment of a training job whose caches, temp files and MLflow database sit under scratch."""
    return {
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{scratch}/hf",
        "HF_DATASETS_CACHE": f"{scratch}/hf/datasets",
        "TMPDIR": f"{scratch}/tmp",
        "HALO_DATA_ROOT": scratch,
        "HALO_IN_CONTAINER": "1",
        "MLFLOW_TRACKING_URI": f"sqlite:///{scratch}/mlflow.db",
        "MLFLOW_EXPERIMENT_NAME": MLFLOW_EXPERIMENT,
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }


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


def snapshot_database(source: Path, target: Path) -> None:
    """Copy a live SQLite database to target as one consistent snapshot, replacing it atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(".partial")
    source_con, staged_con = sqlite3.connect(source), sqlite3.connect(staged)
    try:
        source_con.backup(staged_con)
    finally:
        source_con.close()
        staged_con.close()
    staged.replace(target)


def copy_checkpoint(source: Path, target: Path) -> None:
    """Copy a finished checkpoint, its trainer_state.json last, so a reader that sees that file sees every file."""
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.name != CHECKPOINT_DONE:
            (target / path.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / path.relative_to(source))
    shutil.copy2(source / CHECKPOINT_DONE, target / CHECKPOINT_DONE)


class BucketStore:
    """An HF bucket written through its API by bucket_upload.py, which verifies every file's size; a mounted
    bucket's writes are lost when the job exits before they flush."""

    def __init__(self, bucket: str, scratch: Path) -> None:
        self.bucket, self.staging = bucket, scratch / "upload"

    def _upload(self, source: Path, remote: str, last: str | None = None) -> None:
        command = [f"{UPLOAD_ENV}/bin/python", str(Path(__file__).with_name("bucket_upload.py")), self.bucket]
        command += [str(source), remote, *(["--last", last] if last else [])]
        subprocess.run(command, check=True)

    def put_snapshot(self, database: Path, run_dir: str) -> None:
        staged = self.staging / f"{run_dir}.db"
        snapshot_database(database, staged)
        self._upload(staged, f"{MLFLOW_VOLUME_DIR}/{run_dir}.db")

    def put_checkpoint(self, checkpoint: Path, run_dir: str) -> None:
        self._upload(checkpoint, f"checkpoints/{run_dir}/{checkpoint.name}", last=CHECKPOINT_DONE)


def publish_snapshot(scratch: Path, run_dir: str, store: BucketStore) -> None:
    """Publish a consistent snapshot of the job's MLflow database, once it exists."""
    database = scratch / "mlflow.db"
    if database.exists():
        store.put_snapshot(database, run_dir)


def publish_checkpoints(scratch: Path, run_dir: str, published: set[str], store: BucketStore) -> None:
    """Publish every checkpoint finished (trainer_state.json present) since the last call; raises if one fails."""
    output = scratch / "checkpoints" / run_dir
    for checkpoint in sorted(output.glob("checkpoint-*"), key=lambda p: int(p.name.removeprefix("checkpoint-"))):
        if checkpoint.name not in published and (checkpoint / CHECKPOINT_DONE).exists():
            store.put_checkpoint(checkpoint, run_dir)
            published.add(checkpoint.name)
