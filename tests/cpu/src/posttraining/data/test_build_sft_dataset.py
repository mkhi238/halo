import json

import pytest
from datasets import load_from_disk

from src.posttraining.data.build_sft_dataset import package_dataset


def write_export(directory, train, val, audit_train=None):
    directory.mkdir()
    for name, rows in (("train_sft", train), ("eval_sft", val)):
        (directory / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def counts(rows):
        out = {}
        for r in rows:
            out[f"{r['family']} {r['paradigm']}"] = out.get(f"{r['family']} {r['paradigm']}", 0) + 1
        return out

    audit = {
        "train_rows_by_family_and_paradigm": audit_train or counts(train),
        "val_rows_by_family_and_paradigm": counts(val),
    }
    (directory / "audit.json").write_text(json.dumps(audit))
    return directory


def sample(problem_id, paradigm="milp", family="knapsack"):
    return {
        "sample_id": f"{paradigm}/{problem_id}/data",
        "problem_id": problem_id,
        "family": family,
        "paradigm": paradigm,
        "prompt": [{"role": "user", "content": "q"}],
    }


def test_packages_train_and_validation_as_halos_train_and_test_splits(tmp_path):
    export = write_export(tmp_path / "export", [sample("a"), sample("b", "cp")], [sample("c")])

    package_dataset(export, tmp_path / "dataset")

    saved = load_from_disk(str(tmp_path / "dataset"))
    assert saved["train"]["problem_id"] == ["a", "b"] and saved["test"]["problem_id"] == ["c"]


def test_refuses_counts_that_differ_from_the_audit(tmp_path):
    export = write_export(tmp_path / "export", [sample("a")], [sample("c")], audit_train={"knapsack milp": 2})

    with pytest.raises(ValueError, match="differ from the audit"):
        package_dataset(export, tmp_path / "dataset")


def test_refuses_a_duplicate_sample(tmp_path):
    export = write_export(tmp_path / "export", [sample("a"), sample("a")], [sample("c")])

    with pytest.raises(ValueError, match="duplicate sample IDs"):
        package_dataset(export, tmp_path / "dataset")


def test_refuses_a_problem_in_both_splits(tmp_path):
    export = write_export(tmp_path / "export", [sample("a")], [sample("a", "cp")])

    with pytest.raises(ValueError, match="overlap"):
        package_dataset(export, tmp_path / "dataset")
