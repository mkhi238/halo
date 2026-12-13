"""Load the eval-only benchmarks into the `eval` schema, one table per benchmark."""

import csv
import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path

import duckdb

from src.data.store import connect
from src.eval.sources import fetch, load_sources

logger = logging.getLogger(__name__)

COMMON_COLUMNS = (
    ("problem_id", "VARCHAR PRIMARY KEY"),
    ("source_row", "INTEGER NOT NULL"),
    ("description", "VARCHAR NOT NULL"),
    ("answer", "DOUBLE"),
    ("problem_type", "VARCHAR"),
    ("description_sha256", "VARCHAR NOT NULL"),
    ("raw", "JSON NOT NULL"),
)
DCP_COLUMNS = (
    ("model", "VARCHAR NOT NULL"),
    ("instances", "JSON NOT NULL"),
    ("example_instance", "VARCHAR"),
    ("example_solution", "JSON"),
    ("decision_variables", "JSON NOT NULL"),
)
NO_SOLUTION = "No Best Solution"


def _answer(value: str | float) -> float | None:
    """Gold objective as a float; None where the source marks the problem as having no solution."""
    if isinstance(value, str) and value.strip() == NO_SOLUTION:
        return None
    return float(value)


def _row(problem_id: str, source_row: int, description: str, answer: float | None, problem_type, raw: dict) -> dict:
    return {
        "problem_id": problem_id,
        "source_row": source_row,
        "description": description,
        "answer": answer,
        "problem_type": problem_type,
        "description_sha256": hashlib.sha256(description.encode()).hexdigest(),
        "raw": json.dumps(raw),
    }


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _optimind_answer(value: str) -> float | None:
    """The gold objective, written either bare or as a one-element list such as [18.0]; None where the source marks
    the problem as having no solution."""
    if value.strip() == NO_SOLUTION:
        return None
    answer = json.loads(value)
    if isinstance(answer, list):
        (answer,) = answer
    return float(answer)


def _parse_optimind(name: str, path: Path, source: dict) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    return [
        _row(f"{name}-{i:03d}", i, r["question"], _optimind_answer(r["answer"]), r["problem_class"], r)
        for i, r in enumerate(records)
        if r["question"].strip()
    ]


def _parse_sirl(name: str, path: Path, source: dict) -> list[dict]:
    return [
        _row(f"{name}-{i:03d}", i, r["en_question"], _answer(r["en_answer"]), None, r)
        for i, r in enumerate(_jsonl(path))
    ]


def _parse_logior(name: str, path: Path, source: dict) -> list[dict]:
    excluded = set(source.get("exclude_problem_types", ()))
    return [
        _row(f"{name}-{r['prob_id']}", i, r["description"], _answer(r["ground_truth"]), r["problem_type"], r)
        for i, r in enumerate(_jsonl(path))
        if r["problem_type"] not in excluded
    ]


def _dcp_category(metadata: list[str]) -> str | None:
    return next((line.split(":", 1)[1].strip() for line in metadata if line.startswith("# Category:")), None)


def _parse_dcp(name: str, path: Path, source: dict) -> list[dict]:
    rows = []
    for i, r in enumerate(_jsonl(path)):
        row = _row(f"{name}-{r['id']}", i, r["description"], None, _dcp_category(r["metadata"]), r)
        row |= {
            "model": r["model"],
            "instances": json.dumps(r["instances"]),
            "example_instance": r["example_instance"],
            "example_solution": json.dumps(r["example_solution"]),
            "decision_variables": json.dumps(r["decision_variables"]),
        }
        rows.append(row)
    return rows


PARSERS: dict[str, Callable[[str, Path, dict], list[dict]]] = {
    "industryor": _parse_optimind,
    "mamo_complex": _parse_optimind,
    "optmath_bench": _parse_optimind,
    "logior": _parse_logior,
    "dcp_bench_open": _parse_dcp,
    "nl4opt": _parse_sirl,
    "mamo_easylp": _parse_sirl,
}
EXTRA_COLUMNS = {"dcp_bench_open": DCP_COLUMNS}


def parse_benchmark(name: str, path: Path, source: dict) -> list[dict]:
    """Rows of one benchmark file; raises if the count differs from sources.yaml."""
    rows = PARSERS[name](name, path, source)
    if len(rows) != source["rows"]:
        raise ValueError(f"{name}: parsed {len(rows)} rows, sources.yaml expects {source['rows']}")
    return rows


def _write_table(con: duckdb.DuckDBPyConnection, name: str, rows: list[dict]) -> None:
    columns = COMMON_COLUMNS + EXTRA_COLUMNS.get(name, ())
    con.execute(f"CREATE OR REPLACE TABLE eval.{name} ({', '.join(f'{c} {t}' for c, t in columns)})")
    names = [c for c, _ in columns]
    con.executemany(
        f"INSERT INTO eval.{name} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
        [[row[c] for c in names] for row in rows],
    )


def build_eval_schema(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Fetch, parse and load every eval benchmark in one transaction; returns rows per table."""
    sources = load_sources("eval")
    parsed = {name: parse_benchmark(name, fetch(name, source), source) for name, source in sources.items()}
    con.begin()
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS eval")
        for name, rows in parsed.items():
            _write_table(con, name, rows)
    except Exception:
        con.rollback()
        raise
    con.commit()
    return {name: len(rows) for name, rows in parsed.items()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with connect() as con:
        counts = build_eval_schema(con)
    for name, count in counts.items():
        logger.info("eval.%s: %d", name, count)
    logger.info("total: %d", sum(counts.values()))


if __name__ == "__main__":
    main()
