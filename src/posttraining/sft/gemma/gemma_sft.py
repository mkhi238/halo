"""Gemma 4 26B-A4B supervised fine-tuning on the formulation dataset."""

from pathlib import Path

from datasets import DatasetDict, load_dataset

from src.data.pre_post_training.export_sft import FILES


def load_sft_data(export_dir: Path) -> DatasetDict:
    """Read an export's SFT files as the train and test splits, with the export's own columns."""
    data = load_dataset(
        "json",
        data_files={"train": str(export_dir / FILES["train"][0]), "test": str(export_dir / FILES["eval"][0])},
    )
    if not isinstance(data, DatasetDict):
        raise TypeError(f"expected a DatasetDict from {export_dir}, got {type(data).__name__}")
    return data
