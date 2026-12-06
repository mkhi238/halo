"""Check project DuckDB row counts and references of the problem_frameworks and problem_samples schemas."""

import argparse
import json
import sys
from pathlib import Path

import duckdb

from src.data.generate_numbers.generate_numbers import INSTANCES_PER_PROBLEM
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.paradigms import PARADIGMS
from src.data.pre_post_training.evaluate_data_generator import open_read_only
from src.data.problem_frameworks.problem_store import TABLES as FRAMEWORK_TABLES
from src.data.problem_samples.sample_store import TABLES as SAMPLE_TABLES
from src.data.store import data_root

CHECKS = {
    "orphan_instances": "SELECT count(*) FROM problem_frameworks.instances i ANTI JOIN problem_frameworks.problems p USING (problem_id)",
    "orphan_descriptions": "SELECT count(*) FROM problem_samples.descriptions d ANTI JOIN problem_frameworks.problems p USING (problem_id)",
    "orphan_candidates": "SELECT count(*) FROM problem_samples.candidates c ANTI JOIN problem_samples.descriptions d USING (problem_id, variant)",
    "invalid_truth": """
        SELECT count(*) FROM problem_frameworks.instances WHERE status NOT IN ('optimal', 'infeasible')
        OR (status = 'optimal') <> (true_optimum IS NOT NULL)
        OR (status = 'optimal') <> (reference_solution IS NOT NULL)
    """,
    "invalid_generated_instance_count": f"""
        SELECT count(*) FROM (
            SELECT p.problem_id FROM problem_frameworks.problems p
            LEFT JOIN problem_frameworks.instances i USING (problem_id)
            WHERE p.source = 'generated' GROUP BY p.problem_id HAVING count(i.instance_id) <> {INSTANCES_PER_PROBLEM}
        )
    """,
    "invalid_candidates": f"""
        SELECT count(*) FROM problem_samples.candidates WHERE attempt < 0 OR variant < 0
        OR outcome NOT IN ('passed', 'failed', 'unverified') OR paradigm NOT IN {PARADIGMS}
    """,
    "invalid_family_id": "SELECT count(*) FROM problem_frameworks.problems WHERE (family, family_id) NOT IN "
    + "("
    + ", ".join(f"('{name}', '{info.family_id}')" for name, info in FAMILIES.items())
    + ")",
}


def audit_store(con: duckdb.DuckDBPyConnection) -> dict:
    tables = {f"problem_frameworks.{name}" for name in FRAMEWORK_TABLES} | {
        f"problem_samples.{name}" for name in SAMPLE_TABLES
    }
    counts = {name: con.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in sorted(tables)}
    issues = {name: con.execute(query).fetchone()[0] for name, query in CHECKS.items()}
    benchmarks = {}
    for (name,) in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'eval' ORDER BY table_name"
    ).fetchall():
        identifier = '"' + name.replace('"', '""') + '"'
        benchmarks[name] = con.execute(f"SELECT count(*) FROM eval.{identifier}").fetchone()[0]
    calls = con.execute("SELECT count(*) FROM spend.calls").fetchone()[0]
    return {"rows": counts, "issues": issues, "benchmarks": benchmarks, "api_calls": calls}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=data_root() / "formulation.duckdb")
    args = parser.parse_args()
    with open_read_only(args.db) as con:
        audit = audit_store(con)
    sys.stdout.write(json.dumps(audit, indent=2) + "\n")
    if any(audit["issues"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
