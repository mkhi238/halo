"""Package an audited export_final output as a two-split dataset Halo can load."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset, load_from_disk


def _saved_whole(path: Path, num_rows: dict[str, int]) -> bool:
    """Whether the saved dataset reloads with every row; its files are closed on return, so the folder can move."""
    saved = load_from_disk(str(path))
    return isinstance(saved, DatasetDict) and saved.num_rows == num_rows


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
    for split, audit_split in (("train", "train"), ("test", "val")):
        rows = dataset[split]
        actual = Counter(
            f"{family} {paradigm}" for family, paradigm in zip(rows["family"], rows["paradigm"], strict=True)
        )
        if not actual or actual != audit[f"{audit_split}_rows_by_family_and_paradigm"]:
            raise ValueError(f"{split} counts differ from the audit: {dict(actual)}")
        if len(set(rows["sample_id"])) != len(rows):
            raise ValueError(f"{split} has duplicate sample IDs")
    if overlap := set(dataset["train"]["problem_id"]) & set(dataset["test"]["problem_id"]):
        raise ValueError(f"{len(overlap)} problem IDs overlap across Halo splits")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "dataset"
        dataset.save_to_disk(str(staged))
        if not _saved_whole(staged, dataset.num_rows):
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
