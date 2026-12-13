"""The problem_frameworks schema: problems (family, objective, constraints), their solved instances, and the extra
instances drawn to test each rule when grading an answer."""

import hashlib
import json

import duckdb

from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.store import transaction

SCHEMA = "problem_frameworks"
EVAL_PERCENT = 10
GRPO_PERCENT = 20
SPLITS = {"train", "grpo", "eval"}
TABLES = {
    "problems": """
        problem_id VARCHAR PRIMARY KEY,
        family_id VARCHAR NOT NULL,
        family VARCHAR NOT NULL,
        objective VARCHAR NOT NULL,
        constraints JSON NOT NULL,
        source VARCHAR NOT NULL,
        split VARCHAR""",
    "instances": """
        instance_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        data JSON NOT NULL,
        status VARCHAR NOT NULL,
        true_optimum DOUBLE,
        reference_solution JSON""",
    "rule_instances": """
        instance_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        data JSON NOT NULL,
        status VARCHAR NOT NULL,
        true_optimum DOUBLE,
        reference_solution JSON""",
    "rule_coverage": """
        problem_id VARCHAR PRIMARY KEY,
        picked INTEGER NOT NULL,
        caught INTEGER NOT NULL,
        caught_by_stored INTEGER NOT NULL""",
}


def ensure_problem_frameworks(con: duckdb.DuckDBPyConnection) -> None:
    """Create the schema and its tables if they do not exist."""
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    for table, columns in TABLES.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.{table} ({columns})")
    optimum_type = con.execute(
        "SELECT data_type FROM information_schema.columns"
        " WHERE table_schema = ? AND table_name = 'instances' AND column_name = 'true_optimum'",
        [SCHEMA],
    ).fetchone()[0]
    if optimum_type != "DOUBLE":
        con.execute(f"ALTER TABLE {SCHEMA}.instances ALTER true_optimum TYPE DOUBLE")


def stored_spec(objective: str, constraints: str) -> Spec:
    """The Spec of a problems row, from its objective and its JSON constraints column."""
    return Spec(objective, tuple(json.loads(constraints)))


def _instance_rows(problem_id: str, tag: str, instances: tuple[Instance, ...]) -> list[list]:
    return [
        [
            f"{problem_id}-{tag}{k}",
            problem_id,
            json.dumps(i.data),
            i.result.status,
            i.result.objective,
            json.dumps(i.result.solution) if i.result.solution is not None else None,
        ]
        for k, i in enumerate(instances)
    ]


def write_problem(con: duckdb.DuckDBPyConnection, problem_id: str, problem: Problem) -> None:
    """Insert one generated problem and its instances in one transaction."""
    with transaction(con):
        con.execute(
            f"INSERT INTO {SCHEMA}.problems (problem_id, family_id, family, objective, constraints, source)"
            " VALUES (?, ?, ?, ?, ?, 'generated')",
            [
                problem_id,
                FAMILIES[problem.family].family_id,
                problem.family,
                problem.spec.objective,
                json.dumps(list(problem.spec.constraints)),
            ],
        )
        con.executemany(
            f"INSERT INTO {SCHEMA}.instances VALUES (?, ?, ?, ?, ?, ?)",
            _instance_rows(problem_id, "i", problem.instances),
        )


def write_rule_instances(
    con: duckdb.DuckDBPyConnection, problem_id: str, picked: tuple[Instance, ...], caught: int, caught_by_stored: int
) -> None:
    """Insert a problem's rule-testing instances and its coverage counts in one transaction."""
    with transaction(con):
        if picked:
            con.executemany(
                f"INSERT INTO {SCHEMA}.rule_instances VALUES (?, ?, ?, ?, ?, ?)",
                _instance_rows(problem_id, "r", picked),
            )
        con.execute(
            f"INSERT INTO {SCHEMA}.rule_coverage VALUES (?, ?, ?, ?)",
            [problem_id, len(picked), caught, caught_by_stored],
        )


def _read_instances(con: duckdb.DuckDBPyConnection, table: str, problem_id: str) -> tuple[Instance, ...]:
    rows = con.execute(
        f"SELECT data, status, true_optimum FROM {SCHEMA}.{table} WHERE problem_id = ? ORDER BY instance_id",
        [problem_id],
    ).fetchall()
    return tuple(Instance(json.loads(data), Result(status, optimum, None)) for data, status, optimum in rows)


def get_instances(con: duckdb.DuckDBPyConnection, problem_id: str) -> tuple[Instance, ...]:
    return _read_instances(con, "instances", problem_id)


def get_grading_instances(con: duckdb.DuckDBPyConnection, problem_id: str) -> tuple[Instance, ...]:
    """The stored instances, then the rule-testing ones; raises when the problem's rule instances were never drawn."""
    if con.execute(f"SELECT 1 FROM {SCHEMA}.rule_coverage WHERE problem_id = ?", [problem_id]).fetchone() is None:
        raise LookupError(f"{problem_id}: no rule instances drawn; run discriminating_instances first")
    return get_instances(con, problem_id) + _read_instances(con, "rule_instances", problem_id)


def split_for(problem_id: str) -> str:
    """Return the split a problem_id hashes into; all its rewordings and paradigms share it."""
    bucket = int.from_bytes(hashlib.sha256(problem_id.encode()).digest(), "big") % 100
    if bucket < EVAL_PERCENT:
        return "eval"
    return "grpo" if bucket < EVAL_PERCENT + GRPO_PERCENT else "train"


def assign_splits(con: duckdb.DuckDBPyConnection) -> int:
    """Fill the split of every generated problem that has none and return how many were filled."""
    missing = con.execute(
        "SELECT problem_id FROM problem_frameworks.problems WHERE source = 'generated' AND split IS NULL"
    ).fetchall()
    con.executemany(
        "UPDATE problem_frameworks.problems SET split = ? WHERE problem_id = ?",
        [(split_for(problem_id), problem_id) for (problem_id,) in missing],
    )
    return len(missing)
