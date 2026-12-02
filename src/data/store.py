"""The project's data root and its DuckDB database."""

import os
from pathlib import Path

import duckdb


def data_root() -> Path:
    """Directory holding the database and raw downloads, from FORMULATION_DATA_ROOT."""
    return Path(os.environ.get("FORMULATION_DATA_ROOT", Path.home() / "formulation-data"))


def connect() -> duckdb.DuckDBPyConnection:
    """Open the project database, creating it if needed."""
    root = data_root()
    root.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(root / "formulation.duckdb"))
