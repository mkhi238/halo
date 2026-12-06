import pytest
import yaml

from src.posttraining.sft import sft

EXPECTED = {
    "gemma": ("google/gemma-4-26B-A4B-it", "<|turn>model\n"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "<|im_start|>assistant\n"),
}


def test_every_launcher_model_has_a_config_and_an_expectation():
    assert set(sft.CONFIGS) == set(EXPECTED)


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_config_reads_the_uploaded_dataset_with_the_models_own_template(model):
    config = yaml.safe_load((sft.CONFIG_DIR / sft.CONFIGS[model]).read_text())
    name, template = EXPECTED[model]

    assert config["model_name_or_path"] == name
    assert config["assistant_message_template"] == template
    assert config["dataset"] == [f"{sft.VOLUME_ROOT}/{sft.DATASET_VOLUME_PATH}"]
    assert config["conversation_field"] == "prompt"
    assert config["expert_parallel_size"] == sft.GPUS
    assert config["output_dir"] == f"{sft.VOLUME_ROOT}/checkpoints/{model}-formulation"
