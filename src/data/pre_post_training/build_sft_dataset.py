"""Package an audited local export as a two-split dataset Halo can load."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset, load_from_disk

from src.data.problem_samples.sample_ids import sample_id


def package_dataset(export_dir: Path, output_dir: Path) -> None:
    """Save audited train and validation rows in Halo's train and test splits."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    audit = json.loads((export_dir / "audit.json").read_text(encoding="utf-8"))
    dataset = load_dataset(
        "json",
        data_files={"train": str(export_dir / "train_sft.jsonl"), "test": str(export_dir / "eval_sft.jsonl")},
    )
    if not isinstance(dataset, DatasetDict):
        raise ValueError("Expected a DatasetDict with train and test splits")
    for split, audit_split in (("train", "train"), ("test", "eval")):
        actual = Counter(dataset[split]["paradigm"])
        if not actual or actual != audit["rows_by_split_and_paradigm"][audit_split]:
            raise ValueError(f"{split} counts differ from the audit: {dict(actual)}")
        if "sample_id" in dataset[split].column_names:
            keys = set()
            for row in dataset[split]:
                key = sample_id(row["paradigm"], row["problem_id"], row["variant"])
                if key != row["sample_id"] or key in keys:
                    raise ValueError(f"{split} has a mismatched or duplicate sample ID: {key}")
                keys.add(key)
    if overlap := set(dataset["train"]["problem_id"]) & set(dataset["test"]["problem_id"]):
        raise ValueError(f"{len(overlap)} problem IDs overlap across Halo splits")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "dataset"
        dataset.save_to_disk(str(staged))
        saved = load_from_disk(str(staged))
        if not isinstance(saved, DatasetDict) or saved.num_rows != dataset.num_rows:
            raise RuntimeError("Saved Halo dataset has incomplete splits")
        staged.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    package_dataset(args.export_dir, args.output_dir)


if __name__ == "__main__":
    main()
