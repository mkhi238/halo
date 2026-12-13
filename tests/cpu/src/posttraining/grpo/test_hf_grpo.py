from pathlib import Path

import pytest

from src.posttraining.grpo.hf_grpo import grpo_job_env
from src.posttraining.grpo.train_grpo_job import GRPO_CONFIG_DIR, GRPO_CONFIGS, resolve_config


@pytest.mark.parametrize("model", sorted(GRPO_CONFIGS))
def test_resolve_config_overrides_paths_and_settings(model, tmp_path):
    cfg = resolve_config(
        GRPO_CONFIG_DIR / GRPO_CONFIGS[model],
        model_path="/scratch/init_model",
        dataset_path="/scratch/grpo_data/offline_grpo.jsonl",
        output_dir=tmp_path / "ckpt",
        run_name=f"{model}-grpo-v3",
        settings=[("kl_beta", 0.02), ("learning_rate", 2e-6)],
    )
    assert cfg["model_name_or_path"] == "/scratch/init_model"
    assert cfg["dataset"] == ["/scratch/grpo_data/offline_grpo.jsonl"]
    assert cfg["output_dir"] == str(tmp_path / "ckpt")
    assert cfg["run_name"] == f"{model}-grpo-v3"
    assert cfg["kl_beta"] == 0.02 and cfg["learning_rate"] == 2e-6


def test_grpo_job_env_sets_bucket_and_paths():
    env = grpo_job_env(
        "gemma",
        "formulation-grpo-v3",
        "/mnt/halo/checkpoints/gemma-formulation-v3/checkpoint-50",
        "data/grpo/gemma-formulation-grpo-v3/offline_grpo.jsonl",
        "kl_beta=0.05",
    )
    assert env["GRPO_MODEL"] == "gemma"
    assert env["GRPO_INIT_MODEL"] == "/mnt/halo/checkpoints/gemma-formulation-v3/checkpoint-50"
    assert env["GRPO_DATASET"] == "/mnt/halo/data/grpo/gemma-formulation-grpo-v3/offline_grpo.jsonl"
    assert env["GRPO_SETTINGS"] == "kl_beta=0.05"
    assert Path("src/posttraining/grpo/hf_grpo.sh").is_file()
