"""Evaluate the data generator: per paradigm and run, yields, repair, failure kinds and cost, from the DuckDB store."""

import argparse
import logging
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import duckdb

from src.data.paradigms import PARADIGMS
from src.data.store import data_root

logger = logging.getLogger(__name__)

SNAPSHOT_ATTEMPTS = 5
RUN_PATTERN = r"^(.*)-\d+$"
FAILURE_KINDS = (
    ("format", "answer not in the required format"),
    ("timeout", "timeout"),
    ("load error", "load:"),
    ("crash", "crash:"),
    ("runtime error", "error:"),
    ("bad return", "bad return value"),
    ("wrong status", "status "),
    ("objective not a number", "objective not a number"),
    ("wrong objective", "objective "),
    ("constraint violated", "solution violates"),
    ("solution mismatch", "solution's objective"),
)
METRICS_SQL = """
WITH d AS (
    SELECT regexp_extract(problem_id, '{run}', 1) AS run, problem_id, variant, cost_usd
    FROM problem_samples.descriptions d
    WHERE EXISTS (
        SELECT 1 FROM problem_samples.candidates x
        WHERE x.problem_id = d.problem_id AND x.variant = d.variant AND x.paradigm = '{p}'
    )
),
c AS (
    SELECT regexp_extract(problem_id, '{run}', 1) AS run, problem_id, variant, attempt, outcome, cost_usd
    FROM problem_samples.candidates WHERE paradigm = '{p}'
),
r AS (
    SELECT run, problem_id, variant,
        bool_or(outcome = 'passed') AS passed,
        arg_max(outcome, attempt) AS final,
        bool_or(attempt = 0 AND outcome = 'passed') AS first_passed,
        bool_or(attempt = 0 AND outcome = 'failed') AS first_failed
    FROM c GROUP BY ALL
)
SELECT d_runs.run,
    d_runs.described,
    coalesce(r_runs.formulated, 0),
    coalesce(c_runs.attempts, 0),
    coalesce(c_runs.attempts_passed, 0),
    coalesce(r_runs.first_passed, 0),
    coalesce(r_runs.first_failed, 0),
    coalesce(r_runs.repaired, 0),
    coalesce(r_runs.passed, 0),
    coalesce(r_runs.unverified, 0),
    coalesce(r_runs.problems, 0),
    coalesce(r_runs.problems_passed, 0),
    d_runs.describe_cost,
    coalesce(c_runs.formulate_cost, 0)
FROM (SELECT run, count(*) AS described, coalesce(sum(cost_usd), 0) AS describe_cost FROM d GROUP BY run) d_runs
LEFT JOIN (
    SELECT run, count(*) AS attempts, count(*) FILTER (WHERE outcome = 'passed') AS attempts_passed,
        sum(cost_usd) AS formulate_cost
    FROM c GROUP BY run
) c_runs USING (run)
LEFT JOIN (
    SELECT run, count(*) AS formulated,
        count(*) FILTER (WHERE first_passed) AS first_passed,
        count(*) FILTER (WHERE first_failed) AS first_failed,
        count(*) FILTER (WHERE first_failed AND passed) AS repaired,
        count(*) FILTER (WHERE passed) AS passed,
        count(*) FILTER (WHERE final = 'unverified') AS unverified,
        count(DISTINCT problem_id) AS problems,
        count(DISTINCT problem_id) FILTER (WHERE passed) AS problems_passed
    FROM r GROUP BY run
) r_runs USING (run)
ORDER BY d_runs.run
"""
FIELDS = (
    "run",
    "described",
    "formulated",
    "attempts",
    "attempts_passed",
    "first_passed",
    "first_failed",
    "repaired",
    "passed",
    "unverified",
    "problems",
    "problems_passed",
    "describe_cost",
    "formulate_cost",
)


def failure_kind(reason: str | None) -> str:
    """The kind of a failed candidate, from the start of its reason or of its first failed instance's reason."""
    text = (reason or "").split("first: ", 1)[-1]
    return next((kind for kind, prefix in FAILURE_KINDS if text.startswith(prefix)), "other")


def _ratio(numerator: float, denominator: float) -> str:
    return f"{numerator / denominator:.1%}" if denominator else "-"


def run_metrics(con: duckdb.DuckDBPyConnection, paradigm: str) -> list[dict]:
    """One row per run (problem id without its index): counts and costs of descriptions and candidates."""
    rows = con.execute(METRICS_SQL.format(p=paradigm, run=RUN_PATTERN)).fetchall()
    return [dict(zip(FIELDS, row, strict=True)) for row in rows]


def failure_counts(con: duckdb.DuckDBPyConnection, paradigm: str) -> dict[str, int]:
    """Kinds of the final failed candidate of each rewording that never passed."""
    reasons = con.execute(
        f"""
        SELECT arg_max(failure_reason, attempt) FROM problem_samples.candidates WHERE paradigm = '{paradigm}'
        GROUP BY problem_id, variant
        HAVING NOT bool_or(outcome = 'passed') AND arg_max(outcome, attempt) = 'failed'
        """
    ).fetchall()
    counts: dict[str, int] = {}
    for (reason,) in reasons:
        kind = failure_kind(reason)
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def spend_by_purpose(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    """Ledger of every API call, retries and failed calls included: provider, purpose, calls, failed calls, cost."""
    return con.execute(
        "SELECT provider, purpose, count(*), count(*) FILTER (WHERE NOT ok), sum(cost_usd)"
        " FROM spend.calls GROUP BY ALL ORDER BY 1, 2"
    ).fetchall()


def _table(header: tuple[str, ...], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _run_row(m: dict) -> tuple:
    cost = m["describe_cost"] + m["formulate_cost"]
    decided = m["formulated"] - m["unverified"]
    return (
        m["run"],
        m["described"],
        f"{m['formulated']} ({_ratio(m['formulated'], m['described'])})",
        _ratio(m["first_passed"], m["formulated"]),
        f"{m['repaired']}/{m['first_failed']} ({_ratio(m['repaired'], m['first_failed'])})",
        f"{m['passed']} ({_ratio(m['passed'], decided)})",
        m["unverified"],
        _ratio(m["attempts_passed"], m["attempts"]),
        f"{m['problems_passed']}/{m['problems']}",
        f"${cost:.2f}",
        f"${cost / m['passed']:.4f}" if m["passed"] else "-",
    )


def _total(metrics: list[dict]) -> dict:
    return {"run": "**total**", **{f: sum(m[f] or 0 for m in metrics) for f in FIELDS[1:]}}


def report(con: duckdb.DuckDBPyConnection) -> str:
    """The full evaluation report as markdown."""
    schemas = {row[0] for row in con.execute("SELECT schema_name FROM information_schema.schemata").fetchall()}
    header = (
        "run",
        "described",
        "formulated",
        "first-try pass",
        "repaired",
        "passed rewordings",
        "unverified",
        "per-attempt pass",
        "problems with a pass",
        "cost",
        "$/passed",
    )
    sections = []
    for paradigm in PARADIGMS:
        if (
            "problem_samples" not in schemas
            or not con.execute(
                "SELECT count(*) FROM problem_samples.candidates WHERE paradigm = ?", [paradigm]
            ).fetchone()[0]
        ):
            sections.append(f"## {paradigm.upper()}\n\nNo data yet.")
            continue
        metrics = run_metrics(con, paradigm)
        rows = [_run_row(m) for m in metrics] + [_run_row(_total(metrics))]
        failures = ", ".join(f"{kind} {n}" for kind, n in failure_counts(con, paradigm).items()) or "none"
        sections.append(f"## {paradigm.upper()}\n\n{_table(header, rows)}\n\nFinal failures by kind: {failures}")
    if "spend" in schemas:
        ledger = [(p, purpose, n, bad, f"${cost:.2f}") for p, purpose, n, bad, cost in spend_by_purpose(con)]
        sections.append("## Spend ledger\n\n" + _table(("provider", "purpose", "calls", "failed", "cost"), ledger))
    return "\n\n".join(sections)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=data_root() / "formulation.duckdb")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open_read_only(args.db) as con:
        logger.info("%s", report(con))


if __name__ == "__main__":
    main()
