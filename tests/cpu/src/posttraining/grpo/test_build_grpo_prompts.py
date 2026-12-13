import json

import pytest

from src.data.formulate.response_format import SFT_SYSTEM_PROMPT, paradigm_agnostic_request
from src.eval.benchmark_overlap import DescriptionIndex
from src.posttraining.grpo.build_grpo_prompts import (
    build_grpo_prompts,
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
