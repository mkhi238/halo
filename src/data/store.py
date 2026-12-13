"""The project's data root, its DuckDB database, its transactions and the atomic writing of export folders."""

import json
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

SNAPSHOT_ATTEMPTS = 5


def data_root() -> Path:
    """Directory holding the database and raw downloads, from FORMULATION_DATA_ROOT."""
    return Path(os.environ.get("FORMULATION_DATA_ROOT", Path.home() / "formulation-data"))


def database_path() -> Path:
    """The project DuckDB file under the data root."""
    return data_root() / "formulation.duckdb"


def connect() -> duckdb.DuckDBPyConnection:
    """Open the project database, creating it if needed."""
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


@contextmanager
def transaction(con: duckdb.DuckDBPyConnection):
    """Run the block's writes as one transaction, rolled back when it raises."""
    con.begin()
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise


def _file_version(path: Path) -> tuple[int, int, int, int] | None:
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


@contextmanager
def open_read_only(path: Path):
    """Read a stable database and WAL copy without holding a lock on the live writer."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / path.name
        wal = path.with_name(path.name + ".wal")
        copied_wal = copy.with_name(wal.name)
        for _ in range(SNAPSHOT_ATTEMPTS):
            before = (_file_version(path), _file_version(wal))
            if before[0] is None:
                raise FileNotFoundError(path)
            shutil.copyfile(path, copy)
            if before[1] is None:
                copied_wal.unlink(missing_ok=True)
            else:
                try:
                    shutil.copyfile(wal, copied_wal)
                except FileNotFoundError:
                    continue
            if before == (_file_version(path), _file_version(wal)):
                break
        else:
            raise RuntimeError(f"DuckDB kept changing during snapshot; retry after the current writes settle: {path}")
        logger.info("Snapshot of the database taken %s", datetime.now().isoformat("T", "seconds"))
        con = duckdb.connect(str(copy))
        try:
            yield con
        finally:
            con.close()


def write_export(files: dict[str, list[dict]], audit: dict, output_dir: Path) -> None:
    """Write each JSONL file and audit.json into a staged folder, then rename it to output_dir in one step."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "export"
        staged.mkdir()
        for name, rows in files.items():
            with (staged / name).open("w", encoding="utf-8") as file:
                file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (staged / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged.rename(output_dir)
