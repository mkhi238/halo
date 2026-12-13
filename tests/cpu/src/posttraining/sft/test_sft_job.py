import json
import sqlite3

import pytest
import yaml

from src.posttraining.sft import hf_jobs, sft_job
from src.posttraining.sft.hf_jobs import job_id

EXPECTED = {
    "gemma": ("google/gemma-4-26B-A4B-it", "<|turn>model\n"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "<|im_start|>assistant\n"),
}


class LocalStore:
    """Publishes into a local folder laid out as the bucket is."""

    def __init__(self, root):
        self.root = root

    def put_snapshot(self, database, run_dir):
        sft_job.snapshot_database(database, self.root / sft_job.MLFLOW_VOLUME_DIR / f"{run_dir}.db")

    def put_checkpoint(self, checkpoint, run_dir):
        sft_job.copy_checkpoint(checkpoint, self.root / "checkpoints" / run_dir / checkpoint.name)


def test_every_launcher_model_has_a_config_and_an_expectation():
    assert set(sft_job.CONFIGS) == set(EXPECTED)


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_config_reads_the_uploaded_dataset_with_the_models_own_template(model):
    config = yaml.safe_load((sft_job.CONFIG_DIR / sft_job.CONFIGS[model]).read_text())
    name, template = EXPECTED[model]

    assert config["model_name_or_path"] == name
    assert config["assistant_message_template"] == template
    assert config["dataset"] == [f"{sft_job.VOLUME_ROOT}/{sft_job.DATASET_VOLUME_PATH}"]
    assert config["conversation_field"] == "prompt"
    assert config["expert_parallel_size"] == sft_job.GPUS
    assert config["output_dir"] == f"{sft_job.VOLUME_ROOT}/checkpoints/{model}-formulation"


def test_parse_settings_types_each_value():
    assert sft_job.parse_settings("learning_rate=5e-6, num_train_epochs=1,packing=false,optim=muon") == [
        ("learning_rate", 5e-6),
        ("num_train_epochs", 1),
        ("packing", False),
        ("optim", "muon"),
    ]
    assert sft_job.parse_settings("") == []


@pytest.mark.parametrize("text", ["learning_rate", "=1", "weight_decay="])
def test_parse_settings_refuses_a_pair_without_key_or_value(text):
    with pytest.raises(ValueError, match="key=value"):
        sft_job.parse_settings(text)


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_config_keeps_one_checkpoint_per_epoch_to_choose_between(model):
    config = yaml.safe_load((sft_job.CONFIG_DIR / sft_job.CONFIGS[model]).read_text())

    assert config["eval_strategy"] == "steps" and config["eval_on_start"] is True
    assert config["save_strategy"] == "epoch" and config["save_total_limit"] == config["num_train_epochs"]
    assert config["metric_for_best_model"] == "eval_loss" and config["greater_is_better"] is False
    assert "load_best_model_at_end" not in config


def test_lora_config_trains_adapters_on_the_same_data_and_template_without_expert_parallelism():
    config = yaml.safe_load((sft_job.CONFIG_DIR / sft_job.LORA_CONFIGS["gemma"]).read_text())
    full = yaml.safe_load((sft_job.CONFIG_DIR / sft_job.CONFIGS["gemma"]).read_text())

    assert config["use_peft"] is True and full["use_peft"] is False
    assert "expert_parallel_size" not in config
    assert config["output_dir"] == f"{sft_job.VOLUME_ROOT}/checkpoints/gemma-formulation-lora"
    for key in ("model_name_or_path", "dataset", "conversation_field", "assistant_message_template"):
        assert config[key] == full[key]


@pytest.mark.parametrize("config", sorted(set(sft_job.CONFIGS.values()) | set(sft_job.LORA_CONFIGS.values())))
def test_every_config_reports_to_the_mlflow_database_the_launcher_publishes(config):
    loaded = yaml.safe_load((sft_job.CONFIG_DIR / config).read_text())

    assert loaded["report_to"] == "mlflow"


def test_publish_copies_only_finished_checkpoints_once_in_step_order(tmp_path):
    scratch, root = tmp_path / "scratch", tmp_path / "root"
    output = scratch / "checkpoints" / "gemma-x"
    for step in (100, 50):
        (output / f"checkpoint-{step}" / "nested").mkdir(parents=True)
        (output / f"checkpoint-{step}" / "nested" / "model.safetensors").write_text(f"weights {step}")
        (output / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    (output / "checkpoint-150").mkdir()
    (output / "checkpoint-150" / "model.safetensors").write_text("half written")
    order, published = [], set()
    store = LocalStore(root)
    put = store.put_checkpoint
    store.put_checkpoint = lambda checkpoint, run_dir: (order.append(checkpoint.name), put(checkpoint, run_dir))

    sft_job.publish_checkpoints(scratch, "gemma-x", published, store)
    (output / "checkpoint-50" / "nested" / "model.safetensors").write_text("changed after publishing")
    sft_job.publish_checkpoints(scratch, "gemma-x", published, store)

    copied = root / "checkpoints" / "gemma-x"
    assert order == ["checkpoint-50", "checkpoint-100"]
    assert (copied / "checkpoint-50" / "nested" / "model.safetensors").read_text() == "weights 50"
    assert (copied / "checkpoint-100" / "trainer_state.json").exists()
    assert not (copied / "checkpoint-150").exists()
    assert published == {"checkpoint-50", "checkpoint-100"}


def test_publish_snapshot_waits_for_the_database_then_copies_it(tmp_path):
    scratch, root = tmp_path / "scratch", tmp_path / "root"
    scratch.mkdir()
    store = LocalStore(root)
    sft_job.publish_snapshot(scratch, "gemma-x", store)
    assert not (root / "mlflow").exists()
    con = sqlite3.connect(scratch / "mlflow.db")
    con.execute("CREATE TABLE t (v INTEGER)")
    con.commit()
    con.close()

    sft_job.publish_snapshot(scratch, "gemma-x", store)

    assert sqlite3.connect(root / "mlflow" / "gemma-x.db").execute("SELECT count(*) FROM t").fetchone() == (0,)


def test_job_env_keeps_caches_and_the_mlflow_database_on_scratch():
    env = sft_job.job_env("/scratch")

    assert env["HF_HOME"].startswith("/scratch/") and env["TMPDIR"].startswith("/scratch/")
    assert env["MLFLOW_TRACKING_URI"] == "sqlite:////scratch/mlflow.db"
    assert env["MLFLOW_EXPERIMENT_NAME"] == sft_job.MLFLOW_EXPERIMENT


def test_job_id_reads_the_owner_and_id_from_the_detached_run_line():
    line = "id=6b1c4adecc name=sft-gemma-formulation url=https://huggingface.co/jobs/mkhi238/6b1c4adecc\n"

    assert job_id(line) == "mkhi238/6b1c4adecc"
    with pytest.raises(ValueError, match="no job id"):
        job_id("Hint: something else")


def test_latest_job_stage_reads_the_newest_job_of_that_name(monkeypatch):
    jobs = [
        {"labels": {"name": "sft-gemma-x"}, "created_at": "2026-12-11T20:31:10", "status": "ERROR"},
        {"labels": {"name": "sft-gemma-x"}, "created_at": "2026-12-11T21:27:51", "status": "COMPLETED"},
        {"labels": {"name": "answers-gemma-x-base"}, "created_at": "2026-12-11T22:00:00", "status": "RUNNING"},
    ]
    monkeypatch.setattr(hf_jobs, "run_hf", lambda *args: json.dumps(jobs))

    assert hf_jobs.latest_job_stage("sft-gemma-x") == "COMPLETED"
    assert hf_jobs.latest_job_stage("sft-nemotron-x") is None
