import duckdb
import pytest

from src.data.maintenance import evaluate_results as evaluate
from src.eval.results import DDL


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE SCHEMA evals")
    for table, value_type in (("milp", "DOUBLE"), ("cp", "JSON")):
        con.execute(DDL.format(schema="evals", paradigm=table, solution_type=value_type))
    rows = [
        ("r1", "m1", "nl4opt", "p1", "passed", None),
        ("r1", "m1", "nl4opt", "p2", "failed", "wrong objective"),
        ("r1", "m1", "nl4opt", "p3", "failed", "wrong objective"),
        ("r1", "m1", "nl4opt", "p4", "failed", "no answer"),
        ("r1", "m1", "nl4opt", "p5", "unverified", "timeout"),
        ("r1", "m2", "nl4opt", "p1", "passed", None),
    ]
    for run, model, benchmark, pid, result, reason in rows:
        con.execute(
            "INSERT INTO evals.milp (run_id, model, benchmark, problem_id, benchmark_response, result, reason,"
            " grader_result) VALUES (?, ?, ?, ?, '{}', ?, ?, '{}')",
            [run, model, benchmark, pid, result, reason],
        )
    return con


def test_pass_rate_excludes_unverified_results(con):
    rows = {(r[0], r[1]): r for r in evaluate.summary(con, "milp")}
    assert rows[("r1", "m1")][3:] == (5, 1, 3, 1, "25.0%")
    assert rows[("r1", "m2")][3:] == (1, 1, 0, 0, "100.0%")


def test_failure_reasons_count_failed_results_only_most_common_first(con):
    assert evaluate.failure_reasons(con, "milp") == [("wrong objective", 2), ("no answer", 1)]


def test_report_says_when_a_paradigm_has_no_results(con):
    assert "## cp\n\nNo results imported." in evaluate.report(con)
