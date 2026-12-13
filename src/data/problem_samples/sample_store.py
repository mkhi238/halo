"""The problem_samples schema: the stories written for each problem and the formulations written for them.

numbered_* tables hold the stories that state one optimal instance's numbers in the text, that instance, and the answers
written from them; an answer's based_on names the verified formulation it was rewritten from (NULL: written unaided).
verified_formulations holds, per problem and paradigm, the candidate that passed every stored and rule-testing instance;
formulation_texts the markdown formulation written for it; failed_verifications each candidate that failed that check,
so a resumed run does not grade it again.
"""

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
    "numbered_descriptions": """
        problem_id VARCHAR PRIMARY KEY,
        data JSON NOT NULL,
        true_optimum DOUBLE NOT NULL,
        setting VARCHAR NOT NULL,
        style VARCHAR NOT NULL,
        model VARCHAR NOT NULL,
        text VARCHAR NOT NULL,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE""",
    "numbered_candidates": """
        candidate_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        paradigm VARCHAR NOT NULL,
        attempt INTEGER NOT NULL,
        model VARCHAR NOT NULL,
        code VARCHAR NOT NULL,
        outcome VARCHAR NOT NULL,
        failure_reason VARCHAR,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE,
        based_on VARCHAR,
        UNIQUE (problem_id, paradigm, attempt)""",
    "verified_formulations": """
        problem_id VARCHAR NOT NULL,
        paradigm VARCHAR NOT NULL,
        candidate_id VARCHAR NOT NULL,
        code VARCHAR NOT NULL,
        instances INTEGER NOT NULL,
        PRIMARY KEY (problem_id, paradigm)""",
    "formulation_texts": """
        problem_id VARCHAR NOT NULL,
        paradigm VARCHAR NOT NULL,
        candidate_id VARCHAR NOT NULL,
        model VARCHAR NOT NULL,
        text VARCHAR NOT NULL,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE,
        PRIMARY KEY (problem_id, paradigm)""",
    "reasoning_traces": """
        problem_id VARCHAR NOT NULL,
        paradigm VARCHAR NOT NULL,
        candidate_id VARCHAR NOT NULL,
        model VARCHAR NOT NULL,
        text VARCHAR NOT NULL,
        tokens_in INTEGER,
        tokens_out INTEGER,
        cost_usd DOUBLE,
        PRIMARY KEY (problem_id, paradigm)""",
    "failed_verifications": """
        candidate_id VARCHAR PRIMARY KEY,
        problem_id VARCHAR NOT NULL,
        paradigm VARCHAR NOT NULL,
        instances INTEGER NOT NULL""",
}


def ensure_problem_samples(con: duckdb.DuckDBPyConnection) -> None:
    """Create the schema and its tables if they do not exist."""
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    for table, columns in TABLES.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.{table} ({columns})")
    con.execute(f"ALTER TABLE {SCHEMA}.numbered_candidates ADD COLUMN IF NOT EXISTS based_on VARCHAR")
