"""Paradigm schemas (milp, cp, maxsat) of the project database: problems, instances, descriptions and candidates."""

import json
from typing import Literal, get_args

import duckdb

from src.data.families.base import Problem

Paradigm = Literal["milp", "cp", "maxsat"]
PARADIGMS = get_args(Paradigm)

TABLES = {
    "problems": """
        problem_id VARCHAR PRIMARY KEY,
        family VARCHAR NOT NULL,
        objective VARCHAR NOT NULL,
        constraints JSON NOT NULL,
        source VARCHAR NOT NULL,
        split VARCHAR""",
    "descriptions": """
        problem_id VARCHAR NOT NULL,
        variant INTEGER NOT NULL,
        setting VARCHAR NOT NULL,
        style VARCHAR NOT NULL,
        model VARCHAR NOT NULL,
        text VARCHAR NOT NULL,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE,
        PRIMARY KEY (problem_id, variant)""",
    "instances": """
        instance_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        data JSON NOT NULL,
        status VARCHAR NOT NULL,
        true_optimum BIGINT,
        reference_solution JSON""",
    "candidates": """
        candidate_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        variant INTEGER NOT NULL,
        attempt INTEGER NOT NULL,
        model VARCHAR NOT NULL,
        code VARCHAR NOT NULL,
        outcome VARCHAR NOT NULL,
        failure_reason VARCHAR,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE""",
}


def ensure_paradigm_schema(con: duckdb.DuckDBPyConnection, paradigm: Paradigm) -> None:
    """Create the paradigm's schema and tables if they do not exist."""
    if paradigm not in PARADIGMS:
        raise ValueError(f"unknown paradigm {paradigm!r}; expected one of {PARADIGMS}")
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {paradigm}")
    for table, columns in TABLES.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {paradigm}.{table} ({columns})")


def _insert_problem(con: duckdb.DuckDBPyConnection, paradigm: Paradigm, problem_id: str, problem: Problem) -> None:
    con.execute(
        f"INSERT INTO {paradigm}.problems (problem_id, family, objective, constraints, source)"
        " VALUES (?, ?, ?, ?, 'generated')",
        [problem_id, problem.family, problem.spec.objective, json.dumps(list(problem.spec.constraints))],
    )
    con.executemany(
        f"INSERT INTO {paradigm}.instances VALUES (?, ?, ?, ?, ?, ?)",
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


def write_problem(con: duckdb.DuckDBPyConnection, paradigm: Paradigm, problem_id: str, problem: Problem) -> None:
    """Insert one generated problem and its instances in one transaction."""
    con.begin()
    try:
        _insert_problem(con, paradigm, problem_id, problem)
    except Exception:
        con.rollback()
        raise
    con.commit()
