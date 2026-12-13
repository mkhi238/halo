"""Evaluate imported benchmark results: pass rate per paradigm, run, model and benchmark, and the commonest failure reasons."""

import argparse
import logging
from pathlib import Path

import duckdb

from src.data.store import database_path, open_read_only

logger = logging.getLogger(__name__)

PARADIGM_TABLES = ("milp", "cp")
TOP_REASONS = 5
SUMMARY_SQL = """
SELECT run_id, model, benchmark, count(*),
    count(*) FILTER (WHERE result = 'passed'),
    count(*) FILTER (WHERE result = 'failed'),
    count(*) FILTER (WHERE result = 'unverified')
FROM evals.{paradigm} GROUP BY ALL ORDER BY ALL
"""
REASONS_SQL = """
SELECT coalesce(reason, '(none)'), count(*) FROM evals.{paradigm}
WHERE result = 'failed' GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {limit}
"""


def _table(header: tuple[str, ...], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def summary(con: duckdb.DuckDBPyConnection, paradigm: str) -> list[tuple]:
    """Rows of run, model, benchmark, results, passed, failed, unverified and pass rate over passed plus failed."""
    rows = []
    for run_id, model, benchmark, total, passed, failed, unverified in con.execute(
        SUMMARY_SQL.format(paradigm=paradigm)
    ).fetchall():
        decided = passed + failed
        rate = f"{passed / decided:.1%}" if decided else "-"
        rows.append((run_id, model, benchmark, total, passed, failed, unverified, rate))
    return rows


def failure_reasons(con: duckdb.DuckDBPyConnection, paradigm: str) -> list[tuple]:
    """The commonest reasons among failed results, with their counts."""
    return con.execute(REASONS_SQL.format(paradigm=paradigm, limit=TOP_REASONS)).fetchall()


def report(con: duckdb.DuckDBPyConnection) -> str:
    sections = []
    for paradigm in PARADIGM_TABLES:
        rows = summary(con, paradigm)
        if not rows:
            sections.append(f"## {paradigm}\n\nNo results imported.")
            continue
        header = ("run", "model", "benchmark", "results", "passed", "failed", "unverified", "pass rate")
        reasons = _table(("reason", "failed results"), failure_reasons(con, paradigm))
        sections.append(f"## {paradigm}\n\n{_table(header, rows)}\n\n### Commonest failure reasons\n\n{reasons}")
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=database_path())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open_read_only(args.db) as con:
        logger.info("%s", report(con))


if __name__ == "__main__":
    main()
