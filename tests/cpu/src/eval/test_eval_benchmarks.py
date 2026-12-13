import hashlib
import json

import duckdb
import pytest

from src.data.store import connect, data_root
from src.eval import eval_benchmarks
from src.eval.eval_benchmarks import PARSERS, build_eval_schema, parse_benchmark
from src.eval.sources import fetch, load_sources


def _write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_data_root_reads_env(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path / "root"))
    assert data_root() == tmp_path / "root"


def test_connect_creates_the_database_file(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path / "root"))
    con = connect()
    con.execute("CREATE TABLE t (x INTEGER)")
    con.close()
    assert (tmp_path / "root" / "formulation.duckdb").is_file()


def test_load_sources_returns_the_eval_group():
    sources = load_sources("eval")
    assert {"industryor", "nl4opt", "dcp_bench_open"} <= set(sources)
    assert all({"url", "sha256", "rows"} <= set(entry) for entry in sources.values())


def test_every_eval_source_has_a_parser():
    assert set(PARSERS) == set(load_sources("eval"))


def test_optimind_csv_reads_bom_and_skips_blank_rows(tmp_path):
    path = tmp_path / "industryor.csv"
    path.write_text('﻿problem_class,question,answer\n"[\'Knapsack\']",Pack items,12.5\n,,\n"[]",Route trucks,7\n')
    rows = parse_benchmark("industryor", path, {"rows": 2})
    assert [r["problem_id"] for r in rows] == ["industryor-000", "industryor-002"]
    assert [r["answer"] for r in rows] == [12.5, 7.0]
    assert rows[0]["problem_type"] == "['Knapsack']"


def test_optimind_answers_may_be_one_element_lists(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text('problem_class,question,answer\nLP,q0,[18.0]\nLP,q1,7\nLP,q2,"[1.0, 2.0]"\n')
    with pytest.raises(ValueError):
        parse_benchmark("mamo_complex", path, {"rows": 3})
    path.write_text("problem_class,question,answer\nLP,q0,[18.0]\nLP,q1,7\n")
    assert [r["answer"] for r in parse_benchmark("mamo_complex", path, {"rows": 2})] == [18.0, 7.0]


def test_optimind_no_solution_is_null_and_bad_answer_raises(tmp_path):
    path = tmp_path / "o.csv"
    path.write_text("problem_class,question,answer\nLP,q0, No Best Solution \nLP,q1,[4.5]\n")
    assert [r["answer"] for r in parse_benchmark("optmath_bench", path, {"rows": 2})] == [None, 4.5]
    path.write_text("problem_class,question,answer\nLP,q0,n/a\n")
    with pytest.raises(ValueError):
        parse_benchmark("optmath_bench", path, {"rows": 1})


def test_sirl_no_solution_is_null_and_bad_answer_raises(tmp_path):
    records = [{"en_question": "a", "en_answer": "No Best Solution"}, {"en_question": "b", "en_answer": "10"}]
    rows = parse_benchmark("nl4opt", _write_jsonl(tmp_path / "n.jsonl", records), {"rows": 2})
    assert [r["answer"] for r in rows] == [None, 10.0]
    with pytest.raises(ValueError):
        parse_benchmark(
            "nl4opt", _write_jsonl(tmp_path / "bad.jsonl", [{"en_question": "c", "en_answer": "n/a"}]), {"rows": 1}
        )


def test_logior_drops_excluded_problem_types(tmp_path):
    records = [
        {"prob_id": "prob_001", "description": "a", "ground_truth": 5.0, "problem_type": "NLP"},
        {"prob_id": "prob_002", "description": "b", "ground_truth": 6.0, "problem_type": "MILP"},
    ]
    rows = parse_benchmark(
        "logior", _write_jsonl(tmp_path / "l.jsonl", records), {"rows": 1, "exclude_problem_types": ["NLP"]}
    )
    assert [(r["problem_id"], r["problem_type"]) for r in rows] == [("logior-prob_002", "MILP")]


def test_dcp_keeps_model_instances_and_category(tmp_path):
    record = {
        "id": "abbots_puzzle",
        "metadata": ["#!/usr/bin/python3", "# Category: hakan_examples"],
        "description": "split corn",
        "example_instance": "",
        "instances": [{"n": 3}],
        "model": "from cpmpy import *",
        "framework": "CPMpy",
        "example_solution": {"men": 5},
        "decision_variables": ["men"],
    }
    (row,) = parse_benchmark("dcp_bench_open", _write_jsonl(tmp_path / "d.jsonl", [record]), {"rows": 1})
    assert row["problem_type"] == "hakan_examples"
    assert row["model"] == "from cpmpy import *"
    assert json.loads(row["instances"]) == [{"n": 3}]
    assert row["answer"] is None


def test_row_count_mismatch_raises(tmp_path):
    path = _write_jsonl(tmp_path / "n.jsonl", [{"en_question": "a", "en_answer": "1"}])
    with pytest.raises(ValueError, match="expects 2"):
        parse_benchmark("nl4opt", path, {"rows": 2})


def test_fetch_rejects_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path / "root"))
    upstream = tmp_path / "upstream.jsonl"
    upstream.write_bytes(b"{}\n")
    good = {"url": upstream.as_uri(), "sha256": hashlib.sha256(b"{}\n").hexdigest()}
    assert fetch("x", good).read_bytes() == b"{}\n"
    with pytest.raises(ValueError, match="sha256"):
        fetch("y", {"url": upstream.as_uri(), "sha256": "0" * 64})


def test_build_eval_schema_writes_one_table_per_benchmark(tmp_path, monkeypatch):
    path = _write_jsonl(
        tmp_path / "n.jsonl", [{"en_question": "a", "en_answer": "1"}, {"en_question": "b", "en_answer": "2"}]
    )
    monkeypatch.setattr(
        eval_benchmarks, "load_sources", lambda group: {"nl4opt": {"rows": 2}, "mamo_easylp": {"rows": 2}}
    )
    monkeypatch.setattr(eval_benchmarks, "fetch", lambda name, source: path)
    con = duckdb.connect()
    assert build_eval_schema(con) == {"nl4opt": 2, "mamo_easylp": 2}
    assert con.execute("SELECT answer FROM eval.nl4opt ORDER BY source_row").fetchall() == [(1.0,), (2.0,)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
