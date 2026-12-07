import pytest
import yaml

from src.posttraining.sft import run

EXPECTED = {
    "gemma": ("google/gemma-4-26B-A4B-it", "<|turn>model\n"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "<|im_start|>assistant\n"),
}


def test_every_launcher_model_has_a_config_and_an_expectation():
    assert set(run.CONFIGS) == set(EXPECTED)


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_config_reads_the_uploaded_dataset_with_the_models_own_template(model):
    config = yaml.safe_load((run.CONFIG_DIR / run.CONFIGS[model]).read_text())
    name, template = EXPECTED[model]

    assert config["model_name_or_path"] == name
    assert config["assistant_message_template"] == template
    assert config["dataset"] == [f"{run.VOLUME_ROOT}/{run.DATASET_VOLUME_PATH}"]
    assert config["conversation_field"] == "prompt"
    assert config["expert_parallel_size"] == run.GPUS
    assert config["output_dir"] == f"{run.VOLUME_ROOT}/checkpoints/{model}-formulation"


def test_parse_settings_types_each_value():
    assert run.parse_settings("learning_rate=5e-6, num_train_epochs=1,packing=false,optim=muon") == [
        ("learning_rate", 5e-6),
        ("num_train_epochs", 1),
        ("packing", False),
        ("optim", "muon"),
    ]
    assert run.parse_settings("") == []


@pytest.mark.parametrize("text", ["learning_rate", "=1", "weight_decay="])
def test_parse_settings_refuses_a_pair_without_key_or_value(text):
    with pytest.raises(ValueError, match="key=value"):
        run.parse_settings(text)


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_config_keeps_only_the_lowest_eval_loss_checkpoint(model):
    config = yaml.safe_load((run.CONFIG_DIR / run.CONFIGS[model]).read_text())

    assert config["eval_strategy"] == "steps" and config["eval_on_start"] is True
    assert config["save_strategy"] == "best" and config["save_total_limit"] == 1
    assert config["metric_for_best_model"] == "eval_loss" and config["greater_is_better"] is False
    assert "load_best_model_at_end" not in config
