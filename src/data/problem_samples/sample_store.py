"""The problem_samples schema: the stories written for each problem and the formulations written for them."""

import duckdb

SCHEMA = "problem_samples"
TABLES = {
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
    "candidates": """
        candidate_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        variant INTEGER NOT NULL,
        paradigm VARCHAR NOT NULL,
        attempt INTEGER NOT NULL,
        model VARCHAR NOT NULL,
        code VARCHAR NOT NULL,
        outcome VARCHAR NOT NULL,
        failure_reason VARCHAR,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE,
        UNIQUE (problem_id, variant, paradigm, attempt)""",
}


def ensure_problem_samples(con: duckdb.DuckDBPyConnection) -> None:
    """Create the schema and its tables if they do not exist."""
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    for table, columns in TABLES.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.{table} ({columns})")
