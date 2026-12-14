import json
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import pytest

from src.eval.benchmark_dashboard import mark_superseded
from src.eval.dashboard_app import (
    build_dashboard_payload,
    classify_row_error,
    compute_breakdown,
    create_server,
    list_duckdb_tables,
    preview_duckdb_table,
    rows_to_csv,
    run_readonly_query,
    validate_readonly_sql,
)


def _create_duckdb(path: Path) -> None:
    with duckdb.connect(str(path)) as con:
        for schema in ("evals", "sft"):
            con.execute(f"CREATE SCHEMA {schema}")
            con.execute(
                f"""
                CREATE TABLE {schema}.milp (
                    run_id VARCHAR,
                    model VARCHAR,
                    benchmark VARCHAR,
                    problem_id VARCHAR,
                    result VARCHAR,
                    reason VARCHAR,
                    updated_at TIMESTAMPTZ DEFAULT now()
                )
                """
            )
        evals_rows = [
            ("public-baseline-old", "google/gemma-4", "industryor", "ind-1", "failed", "objective 1, expected 2"),
            ("bench-thinking-gemma", "google/gemma-4", "industryor", "ind-1", "passed", None),
            ("bench-thinking-gemma", "google/gemma-4", "industryor", "ind-2", "passed", None),
            (
                "bench-thinking-gemma",
                "google/gemma-4",
                "industryor",
                "ind-3",
                "failed",
                "answer not in the required MILP format",
            ),
            ("bench-thinking-gemma", "google/gemma-4", "mamo_complex", "mc-1", "passed", None),
            ("bench-thinking-gemma", "google/gemma-4", "mamo_complexlp", "mc-old-1", "failed", "objective 0, exp 5"),
            ("bench-thinking-gemma", "google/gemma-4", "optmath_bench", "opt-1", "failed", "error: ValueError: shape"),
            ("bench-thinking-nemotron", "nvidia/Nemotron-3.5", "industryor", "ind-1", "failed", "error: TypeError"),
            ("bench-thinking-nemotron", "nvidia/Nemotron-3.5", "industryor", "ind-2", "unverified", "timeout"),
        ]
        sft_rows = [
            ("sft-gemma-formulation-r2-step-102", "gemma-sft-r2", "industryor", "ind-1", "failed", "objective 9"),
            ("sft-gemma-formulation-v3-step-80", "gemma-sft-v3", "industryor", "ind-1", "passed", None),
            ("sft-gemma-formulation-v3-step-80", "gemma-sft-v3", "industryor", "ind-2", "failed", "error: IndexError"),
            ("sft-gemma-formulation-v3-step-80", "gemma-sft-v3", "industryor", "ind-3", "passed", None),
            ("sft-gemma-formulation-v3-step-80", "gemma-sft-v3", "mamo_complex", "mc-1", "passed", None),
            ("sft-gemma-formulation-v3-step-80", "gemma-sft-v3", "optmath_bench", "opt-1", "passed", None),
            ("sft-gemma-grpo-v4-step-50", "gemma-grpo-v4", "industryor", "ind-1", "passed", None),
            ("sft-gemma-grpo-v4-step-50", "gemma-grpo-v4", "industryor", "ind-2", "passed", None),
            ("sft-gemma-grpo-v4-step-50", "gemma-grpo-v4", "industryor", "ind-3", "passed", None),
            ("sft-nemotron-formulation-r2-step-96", "nemotron-sft-r2", "industryor", "ind-1", "passed", None),
            (
                "sft-nemotron-formulation-r2-step-96",
                "nemotron-sft-r2",
                "industryor",
                "ind-2",
                "failed",
                "bad return value: {'status': 'infeasible'}",
            ),
            ("sft-nemotron-grpo-v4-step-40", "nemotron-grpo-v4", "industryor", "ind-1", "passed", None),
            ("sft-nemotron-grpo-v4-step-40", "nemotron-grpo-v4", "industryor", "ind-2", "passed", None),
        ]
        sql = "INSERT INTO {schema}.milp (run_id, model, benchmark, problem_id, result, reason) VALUES (?, ?, ?, ?, ?, ?)"
        con.executemany(sql.format(schema="evals"), evals_rows)
        con.executemany(sql.format(schema="sft"), sft_rows)
        mark_superseded(con, "evals", "public-baseline-old", None, "replaced by thinking")
        mark_superseded(con, "evals", None, "mamo_complexlp", "replaced by 210")
        mark_superseded(con, "sft", None, "mamo_complexlp", "replaced by 210")


def _create_mlflow(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(
            """
            CREATE TABLE experiments (experiment_id INTEGER PRIMARY KEY, name TEXT, lifecycle_stage TEXT);
            CREATE TABLE runs (run_uuid TEXT PRIMARY KEY, name TEXT, status TEXT, lifecycle_stage TEXT,
                               experiment_id INTEGER, start_time INTEGER);
            CREATE TABLE tags (key TEXT, value TEXT, run_uuid TEXT);
            CREATE TABLE params (key TEXT, value TEXT, run_uuid TEXT);
            CREATE TABLE metrics (key TEXT, value REAL, timestamp INTEGER, step INTEGER, run_uuid TEXT);
            """
        )
        con.execute("INSERT INTO experiments VALUES (1, 'formulation-sft', 'active')")
        con.executemany(
            "INSERT INTO runs VALUES (?, ?, ?, 'active', 1, ?)",
            [
                ("u-bench", "bench/gemma/sft/r2", "FINISHED", 100),
                ("u-gbase", "gemma-base-thinking", "RUNNING", 200),
                ("u-gr2", "gemma-formulation-r2", "RUNNING", 300),
                ("u-gv3", "gemma-formulation-v3", "RUNNING", 400),
                ("u-nr2", "nemotron-formulation-r2", "RUNNING", 500),
            ],
        )
        con.executemany(
            "INSERT INTO tags VALUES (?, ?, ?)",
            [
                ("bench.kind", "benchmark", "u-bench"),
                ("repro.dataset", "2026-12-12-sft-v3-blended", "u-gv3"),
                ("repro.git_commit", "deadbeef1234", "u-gv3"),
                ("repro.hf_job_id", "hf-job-99", "u-gv3"),
                ("repro.gpus", "8", "u-gv3"),
            ],
        )
        con.executemany(
            "INSERT INTO params VALUES (?, ?, ?)",
            [
                ("learning_rate", "5e-6", "u-gv3"),
                ("num_train_epochs", "1.0", "u-gv3"),
                ("weight_decay", "0.075", "u-gv3"),
                ("per_device_train_batch_size", "1", "u-gv3"),
                ("gradient_accumulation_steps", "16", "u-gv3"),
                ("max_length", "8192", "u-gv3"),
                ("seed", "42", "u-gv3"),
                ("ignored_param", "noop", "u-gv3"),
            ],
        )
        con.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
            [
                ("test/passed_rate", 0.02, 1000, 0, "u-gbase"),
                ("test/num_passed", 11.0, 1000, 0, "u-gbase"),
                ("test/num_rows", 547.0, 1000, 0, "u-gbase"),
                ("train/loss", 1.2, 1000, 10, "u-gr2"),
                ("train/loss", 0.7, 2000, 20, "u-gr2"),
                ("eval/loss", 0.9, 2000, 20, "u-gr2"),
                ("test/passed_rate", 0.90, 2000, 102, "u-gr2"),
                ("test/paradigm/milp_pass_rate", 0.89, 2000, 102, "u-gr2"),
                ("test/paradigm/cp_pass_rate", 0.91, 2000, 102, "u-gr2"),
                ("train/loss", 0.5, 3000, 10, "u-gv3"),
                ("test/passed_rate", 0.94, 3000, 80, "u-gv3"),
                ("test/family/knapsack_pass_rate", 0.97, 3000, 80, "u-gv3"),
                ("test/passed_rate", 0.0, 4000, 0, "u-nr2"),
                ("test/passed_rate", 0.88, 5000, 96, "u-nr2"),
            ],
        )
        con.commit()
    finally:
        con.close()


def test_classify_row_error_and_compute_breakdown():
    assert classify_row_error("passed", None) == "passed"
    assert classify_row_error("unverified", "timeout") == "unverified"
    assert classify_row_error("failed", "answer not in the required MILP format") == "format_error"
    assert classify_row_error("failed", "error: ValueError: bad shape") == "crash"
    assert classify_row_error("failed", "bad return value: {'status': 'infeasible'}") == "false_infeasible"
    assert classify_row_error("failed", "objective 10.0, expected 12.0") == "wrong_objective"

    counts = {
        "passed": 4,
        "format_error": 1,
        "crash": 2,
        "false_infeasible": 1,
        "wrong_objective": 1,
        "unverified": 1,
    }
    bd = compute_breakdown(counts)
    assert bd["total"] == 10
    assert bd["decided"] == 9
    assert bd["executable"] == 6
    assert bd["pass_rate"] == pytest.approx(4 / 9)
    assert bd["coverage_rate"] == pytest.approx(8 / 10)
    assert bd["execution_rate"] == pytest.approx(8 / 10)
    assert bd["precision_on_executable"] == pytest.approx(4 / 6)
    assert bd["crash_rate"] == pytest.approx(2 / 10)
    assert bd["false_infeasible_rate"] == pytest.approx(1 / 10)
    assert bd["wrong_objective_rate"] == pytest.approx(1 / 10)
    assert bd["format_error_rate"] == pytest.approx(1 / 10)
    assert bd["unverified_rate"] == pytest.approx(1 / 10)


def test_dashboard_payload_selects_primary_runs_computes_accuracy_and_paired_diff(tmp_path):
    db_path = tmp_path / "formulation.duckdb"
    mlflow_path = tmp_path / "mlflow.db"
    _create_duckdb(db_path)
    _create_mlflow(mlflow_path)

    payload = build_dashboard_payload(db_path, mlflow_path)
    slots = {slot["key"]: slot for slot in payload["primary_slots"]}
    assert slots["gemma_base"]["run_id"] == "bench-thinking-gemma"
    assert slots["gemma_base"]["superseded_fallback"] is False
    assert slots["gemma_sft"]["run_id"] == "sft-gemma-formulation-v3-step-80"
    assert slots["gemma_grpo"]["run_id"] == "sft-gemma-grpo-v4-step-50"
    assert slots["gemma_grpo"]["stage"] == "grpo"
    assert slots["nemotron_base"]["run_id"] == "bench-thinking-nemotron"
    assert slots["nemotron_sft"]["run_id"] == "sft-nemotron-formulation-r2-step-96"
    assert slots["nemotron_grpo"]["run_id"] == "sft-nemotron-grpo-v4-step-40"
    assert slots["nemotron_grpo"]["stage"] == "grpo"

    older_ids = {r["run_id"] for r in payload["older_runs"]}
    assert older_ids == {"public-baseline-old", "sft-gemma-formulation-r2-step-102"}

    acc = payload["accuracy_matrix"]
    assert acc["industryor"]["gemma_base"] == pytest.approx(2 / 3)
    assert acc["industryor"]["gemma_sft"] == pytest.approx(2 / 3)
    assert acc["industryor"]["gemma_grpo"] == pytest.approx(1.0)
    assert acc["industryor"]["nemotron_grpo"] == pytest.approx(1.0)
    assert acc["combined_3_hard"]["gemma_base"] == pytest.approx(3 / 5)
    assert acc["combined_3_hard"]["gemma_sft"] == pytest.approx(4 / 5)
    assert acc["macro_3_hard"]["gemma_base"] == pytest.approx((2 / 3 + 1.0 + 0.0) / 3)
    assert acc["macro_3_hard"]["gemma_sft"] == pytest.approx((2 / 3 + 1.0 + 1.0) / 3)
    assert acc["macro_all"]["gemma_sft"] == pytest.approx((2 / 3 + 1.0 + 1.0) / 3)
    assert acc["our_test_set"]["gemma_base"] == pytest.approx(0.02)
    assert acc["our_test_set"]["gemma_sft"] == pytest.approx(0.94)
    assert acc["our_test_set"]["nemotron_base"] == pytest.approx(0.0)
    assert acc["our_test_set"]["nemotron_sft"] == pytest.approx(0.88)

    gemma_diff = payload["paired_diffs"]["gemma"]
    ind_row = next(r for r in gemma_diff["rows"] if r["benchmark"] == "industryor")
    assert ind_row["both_pass"] == 1
    assert ind_row["sft_gain"] == 1
    assert ind_row["sft_regression"] == 1
    assert ind_row["both_fail"] == 0
    assert ind_row["net_delta"] == 0
    assert ind_row["regression_modes"] == {"crash": 1}
    assert ind_row["gain_modes"] == {"format_error": 1}
    assert gemma_diff["combined_3_hard"]["label"] == "Combined (3 Hard)"
    assert gemma_diff["combined_3_hard"]["sft_gain"] == 2
    assert gemma_diff["combined_3_hard"]["sft_regression"] == 1
    assert gemma_diff["combined_3_hard"]["net_delta"] == 1

    curve_names = [c["run_name"] for c in payload["training"]["loss_curves"]]
    assert curve_names == ["gemma-formulation-r2", "gemma-formulation-v3"]

    meta_by_name = {m["run_name"]: m for m in payload["training"]["run_metadata"]}
    assert "bench/gemma/sft/r2" not in meta_by_name
    gv3 = meta_by_name["gemma-formulation-v3"]
    assert gv3["params"]["learning_rate"] == "5e-6"
    assert gv3["params"]["max_length"] == "8192"
    assert "ignored_param" not in gv3["params"]
    assert gv3["effective_batch_size"] == 128
    assert gv3["repro"]["dataset"] == "2026-12-12-sft-v3-blended"
    assert gv3["repro"]["git_commit"] == "deadbeef1234"
    assert gv3["repro"]["hf_job_id"] == "hf-job-99"


def test_http_server_serves_html_health_and_api_json(tmp_path):
    db_path = tmp_path / "formulation.duckdb"
    mlflow_path = tmp_path / "mlflow.db"
    _create_duckdb(db_path)
    _create_mlflow(mlflow_path)

    server = create_server("127.0.0.1", 0, db_path, mlflow_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "1. Accuracy Overview" in html
            assert "2. Error Breakdown" in html
            assert "3. Base vs SFT Diff" in html
            assert "4. Training &amp; Test Set" in html
            assert "5. DuckDB Explorer" in html
            assert "Hyperparameters &amp; Reproducibility" in html
            assert "Headline" not in html
            assert "cdn." not in html.lower()

        with urllib.request.urlopen(f"{base_url}/health") as resp:
            assert json.loads(resp.read()) == {"status": "ok"}

        with urllib.request.urlopen(f"{base_url}/api/data") as resp:
            data = json.loads(resp.read())
            assert len(data["primary_slots"]) == 6
            assert [s["key"] for s in data["primary_slots"]] == [
                "gemma_base",
                "gemma_sft",
                "gemma_grpo",
                "nemotron_base",
                "nemotron_sft",
                "nemotron_grpo",
            ]
            assert len(data["benchmark_rows"]) == 11
            assert data["accuracy_matrix"]["our_test_set"]["gemma_sft"] == pytest.approx(0.94)

        with urllib.request.urlopen(f"{base_url}/api/duckdb/tables") as resp:
            tbls = json.loads(resp.read())
            schema_names = [s["schema"] for s in tbls["schemas"]]
            assert "evals" in schema_names and "sft" in schema_names

        with urllib.request.urlopen(f"{base_url}/api/duckdb/preview?schema=sft&table=milp&limit=3") as resp:
            prev = json.loads(resp.read())
            assert prev["total_rows"] == 13
            assert len(prev["rows"]) == 3

        post_req = urllib.request.Request(
            f"{base_url}/api/duckdb/query",
            data=json.dumps({"sql": "SELECT count(*) AS n FROM sft.milp"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(post_req) as resp:
            qres = json.loads(resp.read())
            assert qres["columns"] == ["n"]
            assert qres["rows"] == [[13]]
            assert qres["truncated"] is False

        csv_qs = urllib.parse.urlencode(
            {"sql": "SELECT run_id, result FROM sft.milp LIMIT 2", "format": "csv", "download": "1"}
        )
        with urllib.request.urlopen(f"{base_url}/api/duckdb/query?{csv_qs}") as resp:
            assert "text/csv" in resp.headers["Content-Type"]
            assert "attachment" in resp.headers["Content-Disposition"]
            lines = resp.read().decode("utf-8").strip().splitlines()
            assert lines[0] == "run_id,result"
            assert len(lines) == 3

        bad_req = urllib.request.Request(
            f"{base_url}/api/duckdb/query",
            data=json.dumps({"sql": "DELETE FROM sft.milp"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as bad_exc:
            urllib.request.urlopen(bad_req)
        assert bad_exc.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/missing")
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_duckdb_explorer_sql_validation_and_helpers(tmp_path):
    assert validate_readonly_sql("  SELECT 1; ") == "SELECT 1"
    assert validate_readonly_sql("-- note\nWITH t AS (SELECT 1 AS a) SELECT * FROM t") == (
        "-- note\nWITH t AS (SELECT 1 AS a) SELECT * FROM t"
    )
    for bad in (
        "",
        "DELETE FROM sft.milp",
        "DROP TABLE sft.milp",
        "SELECT 1; DROP TABLE sft.milp",
        "COPY (SELECT 1) TO '/tmp/x.csv'",
        "PRAGMA version",
        "ATTACH '/tmp/other.db'",
    ):
        with pytest.raises(ValueError):
            validate_readonly_sql(bad)

    db_path = tmp_path / "formulation.duckdb"
    _create_duckdb(db_path)
    tables = list_duckdb_tables(db_path)
    counts = {(t["schema"], t["name"]): t["row_count"] for s in tables["schemas"] for t in s["tables"]}
    assert counts[("evals", "milp")] == 9
    assert counts[("sft", "milp")] == 13

    prev = preview_duckdb_table(db_path, "evals", "milp", limit=2)
    assert len(prev["rows"]) == 2 and prev["total_rows"] == 9
    with pytest.raises(ValueError, match="unknown table"):
        preview_duckdb_table(db_path, "evals", "no_such_table")

    res = run_readonly_query(db_path, "SELECT run_id FROM sft.milp", limit=3)
    assert res["row_count"] == 3 and res["truncated"] is True
    assert rows_to_csv(["a", "b"], [[1, None], ["x,y", 2]]) == 'a,b\r\n1,\r\n"x,y",2\r\n'
