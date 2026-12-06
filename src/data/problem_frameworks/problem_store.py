"""The problem_frameworks schema: problems (family, objective, constraints) and their solved instances."""

import json

import duckdb

from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Problem, Result

SCHEMA = "problem_frameworks"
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
        true_optimum BIGINT,
        reference_solution JSON""",
}


def ensure_problem_frameworks(con: duckdb.DuckDBPyConnection) -> None:
    """Create the schema and its tables if they do not exist."""
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    for table, columns in TABLES.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.{table} ({columns})")


def write_problem(con: duckdb.DuckDBPyConnection, problem_id: str, problem: Problem) -> None:
    """Insert one generated problem and its instances in one transaction."""
    con.begin()
    try:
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
            [
                [
                    f"{problem_id}-i{k}",
                    problem_id,
                    json.dumps(i.data),
                    i.result.status,
                    i.result.objective,
                    json.dumps(i.result.solution) if i.result.solution is not None else None,
                ]
                for k, i in enumerate(problem.instances)
            ],
        )
        con.commit()
    except Exception:
        con.rollback()
        raise


def get_instances(con: duckdb.DuckDBPyConnection, problem_id: str) -> tuple[Instance, ...]:
    rows = con.execute(
        f"SELECT data, status, true_optimum FROM {SCHEMA}.instances WHERE problem_id = ? ORDER BY instance_id",
        [problem_id],
    ).fetchall()
    return tuple(Instance(json.loads(data), Result(status, optimum, None)) for data, status, optimum in rows)
