"""Import MILP and DCP-Bench grader results into separate tables in the evals schema."""

import argparse
import json
import logging
from pathlib import Path

import duckdb

from src.data.store import data_root

logger = logging.getLogger(__name__)

DDL = """
CREATE TABLE IF NOT EXISTS {schema}.{paradigm} (
    run_id VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    family VARCHAR,
    solution_value {solution_type},
    benchmark VARCHAR NOT NULL,
    problem_id VARCHAR NOT NULL,
    model_response VARCHAR,
    benchmark_response JSON NOT NULL,
    result VARCHAR NOT NULL CHECK (result IN ('passed', 'failed', 'unverified')),
    reason VARCHAR,
    grader_result JSON NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, model, benchmark, problem_id)
)
"""
DCP_BENCHMARK = "dcp_bench_open"
UNVERIFIED_DCP = {
    "reference_timeout",
    "execution_timeout",
    "memory_limit",
    "execution_error",
    "reference_error",
    "infrastructure_error",
    "no_instance_verified",
    "no_answer",
}


def _read_rows(path: Path, id_key: str) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row[id_key]
            if key in rows:
                raise ValueError(f"{path}: duplicate {id_key} {key}")
            rows[key] = row
    return rows


def load_results(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    model: str,
    paradigm: str,
    results: Path,
    answers: Path,
    schema: str = "evals",
) -> int:
    """Update one run atomically in the given schema and retain independent model and benchmark responses."""
    if paradigm not in ("milp", "cp"):
        raise ValueError(f"Unknown paradigm: {paradigm}")
    if not schema.isidentifier():
        raise ValueError(f"Invalid schema name: {schema!r}")
    id_key = "problem_id" if paradigm == "milp" else "id"
    verdicts = _read_rows(results, id_key)
    responses = _read_rows(answers, id_key)
    if not verdicts or responses.keys() - verdicts.keys():
        raise ValueError("Expected verdicts for all submitted answers")
    references = {}
    if paradigm == "cp":
        references = {
            key: (
                family,
                {
                    "model": reference,
                    "instances": json.loads(instances),
                    "example_solution": json.loads(example) if example else None,
                },
            )
            for key, reference, instances, example, family in con.execute(
                "SELECT problem_id, model, instances, example_solution, problem_type FROM eval.dcp_bench_open"
            ).fetchall()
        }
    records = []
    for key, row in verdicts.items():
        response = responses.get(key, {}).get("text")
        if paradigm == "milp":
            benchmark, reason, outcome = row["source"], row.get("reason"), row["outcome"]
            family = row.get("problem_type")
            solution_value = row["answer"]
            expected = {"objective": solution_value}
        else:
            benchmark = DCP_BENCHMARK
            verdict = row["verdict"]
            reason = verdict.get("reason")
            family, expected = references[f"{benchmark}-{key}"]
            example = expected["example_solution"]
            solution_value = json.dumps(example) if example is not None else None
            if verdict["accepted"] is True:
                outcome = "passed"
            elif verdict["accepted"] is None or reason in UNVERIFIED_DCP:
                outcome = "unverified"
            else:
                outcome = "failed"
        records.append(
            (
                run_id,
                model,
                benchmark,
                key,
                family,
                solution_value,
                response,
                json.dumps(expected),
                outcome,
                reason,
                json.dumps(row),
            )
        )
    con.begin()
    try:
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        for table, value_type in (("milp", "DOUBLE"), ("cp", "JSON")):
            con.execute(DDL.format(schema=schema, paradigm=table, solution_type=value_type))
        con.executemany(
            f"""
            INSERT INTO {schema}.{paradigm} (
                run_id, model, benchmark, problem_id, family, solution_value, model_response,
                benchmark_response, result, reason, grader_result
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (run_id, model, benchmark, problem_id) DO UPDATE SET
                model_response = excluded.model_response, benchmark_response = excluded.benchmark_response,
                family = excluded.family, solution_value = excluded.solution_value,
                result = excluded.result, reason = excluded.reason,
                grader_result = excluded.grader_result, updated_at = now()
            """,
            records,
        )
        con.commit()
    except Exception:
        con.rollback()
        raise
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=data_root() / "formulation.duckdb")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--paradigm", choices=("milp", "cp"), required=True)
    parser.add_argument("--schema", default="evals", help="schema to import into, e.g. sft for fine-tuned models")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error(f"Database does not exist: {args.db}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with duckdb.connect(str(args.db)) as con:
        count = load_results(con, args.run_id, args.model, args.paradigm, args.results, args.answers, args.schema)
    logger.info("Stored %d results in %s.%s", count, args.schema, args.paradigm)


if __name__ == "__main__":
    main()
