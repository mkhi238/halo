import json

import duckdb
import pytest

from src.eval.results import load_results


def test_import_keeps_both_paradigms_and_upserts_one_run(tmp_path):
    scores = tmp_path / "scores.jsonl"
    answers = tmp_path / "answers.jsonl"
    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA eval")
        con.execute(
            "CREATE TABLE eval.dcp_bench_open (problem_id VARCHAR, model VARCHAR, instances JSON, example_solution JSON, problem_type VARCHAR)"
        )
        con.execute("INSERT INTO eval.dcp_bench_open VALUES ('dcp_bench_open-p1', 'reference', '[]', '{}', 'puzzle')")
        answers.write_text(json.dumps({"problem_id": "p1", "text": "first answer"}))
        scores.write_text(json.dumps({"problem_id": "p1", "source": "nl4opt", "answer": 5, "outcome": "passed"}))
        assert load_results(con, "baseline", "model", "milp", scores, answers) == 1
        answers.write_text(json.dumps({"problem_id": "p1", "text": "updated answer"}))
        assert load_results(con, "baseline", "model", "milp", scores, answers) == 1

        answers.write_text(json.dumps({"id": "p1", "text": "cp answer"}))
        scores.write_text(json.dumps({"id": "p1", "verdict": {"accepted": False, "reason": "execution_timeout"}}))
        assert load_results(con, "baseline", "model", "cp", scores, answers) == 1
        rows = con.execute(
            "SELECT 'cp', benchmark, result, model_response, benchmark_response FROM evals.cp "
            "UNION ALL SELECT 'milp', benchmark, result, model_response, benchmark_response FROM evals.milp ORDER BY 1"
        ).fetchall()
        assert [(p, b, o, t, json.loads(ref)) for p, b, o, t, ref in rows] == [
            (
                "cp",
                "dcp_bench_open",
                "unverified",
                "cp answer",
                {"model": "reference", "instances": [], "example_solution": {}},
            ),
            ("milp", "nl4opt", "passed", "updated answer", {"objective": 5}),
        ]
        assert con.execute("SELECT family, solution_value FROM evals.cp").fetchone() == ("puzzle", "{}")
        assert con.execute("SELECT solution_value FROM evals.milp").fetchone() == (5.0,)


def test_import_into_another_schema_leaves_evals_untouched(tmp_path):
    scores = tmp_path / "scores.jsonl"
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({"problem_id": "p1", "text": "tuned answer"}))
    scores.write_text(json.dumps({"problem_id": "p1", "source": "nl4opt", "answer": 5, "outcome": "failed"}))
    with duckdb.connect() as con:
        assert load_results(con, "run", "tuned", "milp", scores, answers, schema="sft") == 1
        assert con.execute("SELECT model, result, model_response FROM sft.milp").fetchall() == [
            ("tuned", "failed", "tuned answer")
        ]
        assert con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'evals'"
        ).fetchone() == (0,)
        with pytest.raises(ValueError, match="Invalid schema name"):
            load_results(con, "run", "tuned", "milp", scores, answers, schema="sft; DROP TABLE x")
