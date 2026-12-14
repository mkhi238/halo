import json

import pytest

from src.data.formulate.response_format import SFT_SYSTEM_PROMPT, paradigm_agnostic_request
from src.eval.benchmark_overlap import DescriptionIndex
from src.posttraining.grpo.build_grpo_prompts import (
    build_grpo_prompts,
    classify_problem_kind,
    collect_grpo_prompts,
    sample_grpo_prompts,
)
from tests.cpu.src.posttraining.data.test_export_sft import BENCHMARK, database

__all__ = ["database"]


def _raw_row(question: str, answer: object = 42.0) -> str:
    return json.dumps({"input": question, "output": "gurobi code", "answer": answer}) + "\n"


def test_collect_grpo_prompts_filters_excluded_overlap_oversized_invalid_and_dups(tmp_path):
    source = tmp_path / "OptMATH-Train.jsonl"
    bench_text = "A logistics depot dispatches five trucks across seven regional warehouses at minimal cost."
    clean_text = "A bakery bakes loaves and rolls using flour and yeast to maximize daily profit."
    source.write_text(
        "".join(
            [
                _raw_row(f"# Question:\n{clean_text}\n# Note: Use Gurobi.", 125.5),
                _raw_row(f"# Question:\n{clean_text}\n# Note: duplicate question.", 125.5),
                _raw_row("Excluded SFT row already translated earlier.", 10.0),
                _raw_row(bench_text, 99.0),
                _raw_row("x" * 100, 5.0),
                _raw_row("Bad non-numeric answer row.", "not-a-number"),
                _raw_row("Another distinct factory blends three alloys under strict purity rules.", 77.0),
            ]
        ),
        encoding="utf-8",
    )
    index = DescriptionIndex()
    index.add(bench_text, "industryor")

    eligible, stats = collect_grpo_prompts(source, index, excluded_ids={"native_optmath-2"}, max_question_chars=90)

    assert [row["problem_id"] for row in eligible] == ["native_optmath-0", "native_optmath-6"]
    assert [row["paradigm"] for row in eligible] == ["milp", "milp"]
    assert eligible[0]["true_optimum"] == 125.5
    assert eligible[0]["messages"] == [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": paradigm_agnostic_request(clean_text, target_paradigm="milp")},
    ]
    assert eligible[1]["messages"][1]["content"] == paradigm_agnostic_request(
        "Another distinct factory blends three alloys under strict purity rules.", target_paradigm="milp"
    )
    mixed, _ = collect_grpo_prompts(
        source, index, excluded_ids={"native_optmath-2"}, max_question_chars=90, open_choice_every=2
    )
    assert [row["paradigm"] for row in mixed] == ["any", "milp"]
    assert stats == {
        "scanned": 7,
        "excluded_id": 1,
        "invalid": 1,
        "too_long": 1,
        "benchmark_overlap": 1,
        "jaccard_overlap": 0,
        "duplicate_question": 1,
        "eligible": 2,
    }


def test_build_grpo_prompts_end_to_end_and_deterministic_sampling(database, tmp_path):
    db_path, _ = database
    source = tmp_path / "OptMATH-Train.jsonl"
    source.write_text(
        "".join(
            [
                _raw_row(BENCHMARK, 10.0),
                _raw_row("Problem alpha allocates nurses to hospital shifts to minimize overtime pay.", 11.0),
                _raw_row("Problem beta selects wind turbine sites subject to budget and grid caps.", 22.0),
                _raw_row("Problem gamma schedules steel mill batches to minimize tardiness penalty.", 33.0),
            ]
        ),
        encoding="utf-8",
    )
    exclude = tmp_path / "native_optmath.jsonl"
    exclude.write_text(json.dumps({"problem_id": "native_optmath-1"}) + "\n", encoding="utf-8")

    out_a = tmp_path / "grpo_a.jsonl"
    out_b = tmp_path / "grpo_b.jsonl"
    stats_a = build_grpo_prompts(source, db_path, out_a, count=2, seed=999, exclude_paths=(exclude,))
    build_grpo_prompts(source, db_path, out_b, count=2, seed=999, exclude_paths=(exclude,))

    rows_a = [json.loads(line) for line in out_a.read_text(encoding="utf-8").splitlines()]
    rows_b = [json.loads(line) for line in out_b.read_text(encoding="utf-8").splitlines()]
    assert rows_a == rows_b
    assert {row["problem_id"] for row in rows_a} == {"native_optmath-2", "native_optmath-3"}
    assert stats_a["benchmark_overlap"] == 1 and stats_a["excluded_id"] == 1 and stats_a["sampled"] == 2
    with pytest.raises(FileExistsError):
        build_grpo_prompts(source, db_path, out_a, count=1, seed=999)
    with pytest.raises(ValueError, match="count must be > 0"):
        sample_grpo_prompts(rows_a, 0, 999)


def test_classify_problem_kind_and_balanced_open_choice_sampling(database, tmp_path):
    assert classify_problem_kind("x = m.addVars(n, vtype=GRB.BINARY)") == "pure_integer"
    assert classify_problem_kind("x = m.addVars(n, name='flow')") == "continuous_lp"
    assert classify_problem_kind("y = m.addVars(n, vtype=GRB.BINARY)\nx = m.addVars(n, name='q')") == "mixed_int_cont"

    db_path, _ = database
    source = tmp_path / "OptMATH-Train.jsonl"
    source.write_text(
        "".join(
            [
                json.dumps({"input": "Pure integer knapsack item selection problem.", "output": "m.addVars(n, vtype=GRB.BINARY)", "answer": 10.0}) + "\n",
                json.dumps({"input": "Pure integer graph coloring assignment problem.", "output": "m.addVars(n, vtype=GRB.INTEGER)", "answer": 11.0}) + "\n",
                json.dumps({"input": "Continuous linear flow across warehouses problem.", "output": "m.addVars(n, vtype=GRB.CONTINUOUS)", "answer": 12.0}) + "\n",
                json.dumps({"input": "Continuous resource blending supply chain problem.", "output": "m.addVars(n, name='x')", "answer": 13.0}) + "\n",
                json.dumps({"input": "Mixed facility opening and continuous shipments.", "output": "m.addVars(n, vtype=GRB.BINARY)\nm.addVars(n, vtype=GRB.CONTINUOUS)", "answer": 14.0}) + "\n",
                json.dumps({"input": "Mixed lot sizing setup binary and continuous stock.", "output": "m.addVars(n, vtype=GRB.BINARY)\nm.addVars(n, name='q')", "answer": 15.0}) + "\n",
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "grpo_open_balanced.jsonl"
    stats = build_grpo_prompts(source, db_path, out, count=3, seed=42, open_choice_every=1, balanced=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all(row["paradigm"] == "any" for row in rows)
    assert stats["sampled_by_paradigm"] == {"any": 3}
    assert stats["sampled_by_kind"] == {"continuous_lp": 1, "mixed_int_cont": 1, "pure_integer": 1}
