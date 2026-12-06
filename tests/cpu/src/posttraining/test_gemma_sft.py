import json

import datasets
import pytest

from src.posttraining.sft.gemma.gemma_sft import load_sft_data


@pytest.fixture(autouse=True)
def quiet_progress_bars():
    datasets.disable_progress_bars()
    yield
    datasets.enable_progress_bars()


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_load_sft_data_maps_the_export_files_to_train_and_test(tmp_path):
    answer = {"role": "assistant", "content": "<PARADIGM>MILP</PARADIGM>\n<MODEL>x</MODEL>"}
    _write(
        tmp_path / "train_sft.jsonl",
        [{"problem_id": "a", "prompt": [answer]}, {"problem_id": "b", "prompt": [answer]}],
    )
    _write(tmp_path / "eval_sft.jsonl", [{"problem_id": "c", "prompt": [answer]}])
    _write(tmp_path / "heldout.jsonl", [{"problem_id": "d", "prompt": []}])

    data = load_sft_data(tmp_path)

    assert set(data) == {"train", "test"}
    assert data["train"]["problem_id"] == ["a", "b"]
    assert data["test"]["problem_id"] == ["c"]
    assert data["train"][0]["prompt"] == [answer]


def test_load_sft_data_refuses_an_export_with_the_old_file_names(tmp_path):
    _write(tmp_path / "train.jsonl", [{"problem_id": "a", "prompt": []}])
    _write(tmp_path / "eval.jsonl", [{"problem_id": "b", "prompt": []}])

    with pytest.raises(FileNotFoundError):
        load_sft_data(tmp_path)
