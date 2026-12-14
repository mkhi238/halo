import duckdb
import pytest
from mlflow.tracking import MlflowClient

from src.eval.benchmark_dashboard import (
    EXPERIMENT,
    log_repro_metadata,
    mark_superseded,
    model_family,
    parse_sft_run_id,
    publish,
    run_metrics,
    run_scores,
)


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
    assert metrics["benchmark/combined_3_hard/num_passed"] == 1
    assert metrics["benchmark/combined_3_hard/pass_rate"] == pytest.approx(1 / 3)
    assert metrics["benchmark/combined_3_hard/accuracy"] == pytest.approx(1 / 3)
    assert metrics["benchmark/industryor/accuracy"] == pytest.approx(0.5)
    assert metrics["benchmark/macro_3_hard/pass_rate"] == pytest.approx(0.25)
    assert metrics["benchmark/macro_3_hard/accuracy"] == pytest.approx(0.25)
    assert metrics["benchmark/macro_all/pass_rate"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)
    assert metrics["benchmark/macro_all/accuracy"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)
    assert metrics["benchmark/headline/num_passed"] == 1
    assert metrics["benchmark/headline/pass_rate"] == pytest.approx(1 / 3)
    assert metrics["benchmark/headline/accuracy"] == pytest.approx(1 / 3)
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


def test_parse_sft_run_id_extracts_training_run_and_step():
    assert parse_sft_run_id("sft-gemma-formulation-v3-step-67") == ("gemma-formulation-v3", 67)
    assert parse_sft_run_id("sft-gemma-adamw-lr1e-5-step72") == ("gemma-adamw-lr1e-5", 72)
    assert parse_sft_run_id("bench-thinking-google-gemma") is None


def test_publish_syncs_metrics_params_and_repro_tags_idempotently(tmp_path):
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = client.create_experiment(EXPERIMENT)
    train_id = client.create_run(exp_id, run_name="gemma-formulation-v3").info.run_id
    client.log_param(train_id, "learning_rate", "5e-6")
    client.log_param(train_id, "num_train_epochs", "1.0")
    client.log_param(train_id, "seed", "42")
    client.log_param(train_id, "unrelated_param", "ignored")

    tagged_id = log_repro_metadata(
        client,
        "gemma-formulation-v3",
        {"repro.git_commit": "abc1234", "repro.dataset": "2026-12-12-sft-v3-blended", "repro.hf_job_id": "job-1"},
        terminate=True,
    )
    assert tagged_id == train_id
    assert client.get_run(train_id).info.status == "FINISHED"

    con = _db(
        [
            ("sft", "sft-gemma-formulation-v3-step-67", "gemma-sft-v3", "industryor", "passed"),
            ("sft", "sft-gemma-formulation-v3-step-67", "gemma-sft-v3", "industryor", "failed"),
            ("evals", "bench-thinking-gemma", "google/gemma-4", "industryor", "passed"),
        ]
    )
    assert publish(con, client) == 2
    assert publish(con, client) == 2

    train_run = client.get_run(train_id)
    hist = client.get_metric_history(train_id, "benchmark/industryor/pass_rate")
    assert any(m.step == 67 and m.value == pytest.approx(0.5) for m in hist)
    assert train_run.data.tags["repro.dataset"] == "2026-12-12-sft-v3-blended"

    bench_runs = {
        r.data.tags["bench.run_id"]: r
        for r in client.search_runs([exp_id], "tags.`bench.kind` = 'benchmark'", max_results=20)
    }
    sft_bench = bench_runs["sft.sft-gemma-formulation-v3-step-67"]
    assert sft_bench.data.params["learning_rate"] == "5e-6"
    assert sft_bench.data.params["num_train_epochs"] == "1.0"
    assert sft_bench.data.params["seed"] == "42"
    assert "unrelated_param" not in sft_bench.data.params
    assert sft_bench.data.tags["repro.git_commit"] == "abc1234"
    assert sft_bench.data.tags["repro.dataset"] == "2026-12-12-sft-v3-blended"
    assert sft_bench.data.tags["repro.duckdb_run_id"] == "sft-gemma-formulation-v3-step-67"
    assert sft_bench.data.tags["repro.schema"] == "sft"
    assert sft_bench.data.tags["repro.checkpoint_step"] == "67"
    assert sft_bench.data.tags["repro.training_run"] == "gemma-formulation-v3"

    base_bench = bench_runs["evals.bench-thinking-gemma"]
    assert base_bench.data.tags["repro.duckdb_run_id"] == "bench-thinking-gemma"
    assert base_bench.data.tags["repro.schema"] == "evals"
    assert base_bench.data.tags["repro.checkpoint_step"] == "0"


def test_log_repro_metadata_rejects_missing_run(tmp_path):
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    client.create_experiment(EXPERIMENT)
    with pytest.raises(ValueError, match="no active MLflow run"):
        log_repro_metadata(client, "nonexistent-run", {"repro.git_commit": "000"})
