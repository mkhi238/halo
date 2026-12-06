import duckdb
import pytest

from src.data.pre_post_training import evaluate_data_generator as evaluate
from src.data.problem_samples.sample_store import ensure_problem_samples


def _candidate(con, pid, variant, attempt, outcome, reason=None, cost=0.01):
    con.execute(
        "INSERT INTO problem_samples.candidates VALUES (?, ?, ?, 'milp', ?, 'm', 'code', ?, ?, 1, 1, ?)",
        [f"milp/{pid}-v{variant}-a{attempt}", pid, variant, attempt, outcome, reason, cost],
    )


@pytest.fixture
def con():
    con = duckdb.connect()
    ensure_problem_samples(con)
    for pid in ("knap-s1-00001", "knap-s1-00002", "assign-s9-00001"):
        for variant in (0, 1):
            con.execute(
                "INSERT INTO problem_samples.descriptions VALUES (?, ?, 's', 's', 'm', 't', 1, 1, 0.001)",
                [pid, variant],
            )
    _candidate(con, "knap-s1-00001", 0, 0, "passed")
    _candidate(con, "knap-s1-00001", 1, 0, "failed", "1/5 instances failed; first: objective 3.0, expected 4")
    _candidate(con, "knap-s1-00001", 1, 1, "passed")
    _candidate(con, "knap-s1-00002", 0, 0, "failed", "answer not in the required format")
    _candidate(con, "knap-s1-00002", 0, 1, "failed", "5/5 instances failed; first: error: Traceback")
    _candidate(con, "knap-s1-00002", 1, 0, "unverified", "timeout on some instance")
    return con


def test_runs_split_by_problem_id_prefix_and_count_rewordings_not_attempts(con):
    metrics = {m["run"]: m for m in evaluate.run_metrics(con, "milp")}
    assert set(metrics) == {"knap-s1"}
    knap = metrics["knap-s1"]
    assert (knap["described"], knap["formulated"], knap["attempts"], knap["attempts_passed"]) == (4, 4, 6, 2)
    assert (knap["first_passed"], knap["first_failed"], knap["repaired"]) == (1, 2, 1)
    assert (knap["passed"], knap["unverified"], knap["problems"], knap["problems_passed"]) == (2, 1, 2, 1)
    assert knap["formulate_cost"] == pytest.approx(0.06)
    assert "assign-s9" not in metrics


def test_failure_counts_use_the_last_attempt_of_rewordings_that_never_passed(con):
    assert evaluate.failure_counts(con, "milp") == {"runtime error": 1}


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        ("answer not in the required format", "format"),
        ("load: SyntaxError", "load error"),
        ("crash: exit -9: ", "crash"),
        ("2/5 instances failed; first: status infeasible, expected optimal", "wrong status"),
        ("2/5 instances failed; first: objective not a number: None", "objective not a number"),
        ("2/5 instances failed; first: objective 1.0, expected 2", "wrong objective"),
        ("1/5 instances failed; first: solution violates a constraint or is malformed", "constraint violated"),
        ("something new", "other"),
    ],
)
def test_failure_kind(reason, kind):
    assert evaluate.failure_kind(reason) == kind


def test_report_marks_paradigms_without_data(con):
    text = evaluate.report(con)
    assert "| **total** | 4 | 4 (100.0%) |" in text
    assert "## CP\n\nNo data yet." in text


def test_descriptions_without_a_cost_do_not_break_the_report(con):
    for pid in ("optmath_train-r00000", "outside-00001"):
        con.execute(
            "INSERT INTO problem_samples.descriptions VALUES (?, 0, 'e', 's', 'source', 't', NULL, NULL, NULL)", [pid]
        )
        _candidate(con, pid, 0, 0, "failed", "answer not in the required format", cost=0)
    metrics = {m["run"]: m for m in evaluate.run_metrics(con, "milp")}
    assert metrics["outside"]["describe_cost"] == 0
    assert "| outside | 1 | 1 (100.0%) |" in evaluate.report(con)


def test_open_read_only_reads_a_snapshot_and_leaves_the_database_unchanged(tmp_path):
    path = tmp_path / "formulation.duckdb"
    with duckdb.connect(str(path)) as writer:
        writer.execute("CREATE TABLE t AS SELECT 1 AS x")
    with evaluate.open_read_only(path) as snapshot:
        assert snapshot.execute("SELECT x FROM t").fetchall() == [(1,)]
        snapshot.execute("INSERT INTO t VALUES (2)")
    with duckdb.connect(str(path), read_only=True) as reader:
        assert reader.execute("SELECT count(*) FROM t").fetchone()[0] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
