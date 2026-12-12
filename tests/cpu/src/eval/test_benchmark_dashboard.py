import duckdb
import pytest

from src.eval.benchmark_dashboard import mark_superseded, model_family, run_metrics, run_scores


def _db(rows):
    con = duckdb.connect()
    for schema in ("evals", "sft"):
        con.execute(f"CREATE SCHEMA {schema}")
        con.execute(f"CREATE TABLE {schema}.milp (run_id VARCHAR, model VARCHAR, benchmark VARCHAR, result VARCHAR)")
    for schema, *row in rows:
        con.execute(f"INSERT INTO {schema}.milp VALUES (?, ?, ?, ?)", row)
    return con


ROWS = [
    ("sft", "r2", "gemma-sft", "industryor", "passed"),
    ("sft", "r2", "gemma-sft", "industryor", "failed"),
    ("sft", "r2", "gemma-sft", "mamo_complexlp", "passed"),
    ("sft", "r2", "gemma-sft", "mamo_complex", "failed"),
    ("sft", "r2", "gemma-sft", "nl4opt", "passed"),
    ("sft", "r2", "gemma-sft", "nl4opt", "unverified"),
    ("evals", "base", "google/gemma-4", "industryor", "passed"),
]


def test_a_superseded_benchmark_is_logged_apart_and_left_out_of_the_totals():
    con = _db(ROWS)
    mark_superseded(con, "sft", None, "mamo_complexlp", "replaced by the 210-row set")
    (run,) = [r for r in run_scores(con) if r["schema"] == "sft"]
    metrics = run_metrics(run)
    assert metrics["benchmark/superseded/mamo_complexlp/num_passed"] == 1
    assert "benchmark/mamo_complexlp/pass_rate" not in metrics
    assert metrics["benchmark/headline/num_passed"] == 1
    assert metrics["benchmark/headline/pass_rate"] == pytest.approx(1 / 3)
    assert metrics["benchmark/all/num_passed"] == 2
    assert metrics["benchmark/all/num_unverified"] == 1
    assert metrics["benchmark/all/pass_rate"] == pytest.approx(2 / 4)


def test_superseding_a_run_marks_only_that_run_in_that_schema():
    con = _db(ROWS + [("sft", "base", "gemma-sft", "industryor", "passed")])
    mark_superseded(con, "evals", "base", None, "thinking off")
    status = {(r["schema"], r["run_id"]): r["superseded"] for r in run_scores(con)}
    assert status == {("evals", "base"): True, ("sft", "r2"): False, ("sft", "base"): False}


def test_runs_read_without_any_superseded_table():
    assert {r["run_id"] for r in run_scores(_db(ROWS))} == {"r2", "base"}


def test_an_unknown_model_family_is_refused():
    assert model_family("nvidia/NVIDIA-Nemotron-3.5-Lightning") == "nemotron"
    with pytest.raises(ValueError, match="model family"):
        model_family("mistral-7b")
