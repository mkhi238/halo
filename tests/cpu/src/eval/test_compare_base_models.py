import duckdb
import pytest

from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.eval.compare_base_models import (
    benchmark_prompts,
    generated_prompts,
    held_out_prompts,
    index_answers,
    score,
    score_benchmark,
)


def _answer(body: str) -> str:
    return f"<PARADIGM>MILP</PARADIGM><MODEL>def solve(data):\n    {body}</MODEL>"


def _optimal(objective: float) -> str:
    return _answer(f"return {{'status': 'optimal', 'objective': {objective}, 'solution': None}}")


INFEASIBLE_ANSWER = _answer("return {'status': 'infeasible', 'objective': None, 'solution': None}")
KNAPSACK_DATA = {"n_items": 2, "n_dims": 1, "value": [3, 4], "weight": [[2, 3]], "capacity": [3]}


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE SCHEMA eval")
    for table in ("industryor", "mamo_complexlp", "optmath_bench", "logior"):
        con.execute(f"CREATE TABLE eval.{table} (problem_id VARCHAR, description VARCHAR, answer DOUBLE)")
        con.executemany(
            f"INSERT INTO eval.{table} VALUES (?, ?, ?)",
            [[f"{table}-{i:03d}", f"statement {i}", 10.0 + i] for i in range(4)],
        )
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    problem = Problem("knapsack", Spec("max_value", ()), (Instance(KNAPSACK_DATA, Result(OPTIMAL, 4, None)),))
    for index in range(3):
        problem_id = f"knapsack-s1-{index:05d}"
        write_problem(con, problem_id, problem)
        con.execute(
            "INSERT INTO problem_samples.descriptions VALUES (?, 0, 's', 't', 'm', 'pack', 1, 1, 0.0)", [problem_id]
        )
    con.execute(
        "INSERT INTO problem_frameworks.problems VALUES ('optmath_train-r00000', 'x', 'external', 'external', '{}', 'optmath_train', 'train')"
    )
    con.execute(
        "INSERT INTO problem_samples.descriptions VALUES ('optmath_train-r00000', 0, 'e', 's', 'source', 'x', 0, 0, 0)"
    )
    yield con
    con.close()


def test_benchmark_prompts_sample_each_benchmark_and_carry_the_gold_answer(con):
    rows = benchmark_prompts(con, per_benchmark=2, seed=0)
    assert [r["set"] for r in rows].count("industryor") == 2 and len(rows) == 8
    first = rows[0]
    assert first["paradigm"] == "milp" and first["answer"] == 10.0 + int(first["id"][-3:])
    assert first["messages"][0]["role"] == "system" and first["messages"][-1]["content"].startswith("statement")
    assert benchmark_prompts(con, 2, seed=0) == rows


def test_generated_prompts_limit_per_family_and_skip_outside_data(con):
    rows = generated_prompts(con, "milp", per_family=2, seed=0)
    assert len(rows) == 2
    assert {r["family"] for r in rows} == {"knapsack"}
    assert rows[0]["spec"] == ["max_value", []] and rows[0]["set"] == "generated_milp"


def test_frozen_held_out_task_scores_without_database():
    row = {
        "problem_id": "knapsack-held",
        "paradigm": "milp",
        "family": "knapsack",
        "source": "generated",
        "variant": 1,
        "objective": "max_value",
        "constraints": [],
        "instances": [{"data": KNAPSACK_DATA, "status": "optimal", "true_optimum": 4}],
        "prompt": [{"role": "system", "content": "solver"}, {"role": "user", "content": "pack"}],
    }
    prompts = held_out_prompts([row])
    assert prompts[0]["id"] == "knapsack-held/1"
    assert prompts[0]["messages"][-1] == {"role": "user", "content": "pack"}
    right = _answer("return {'status': 'optimal', 'objective': 4, 'solution': {'take': [0, 1]}}")
    assert score(prompts, {("held_out_milp", "milp", "knapsack-held/1"): right}) == {
        "held_out_milp": {"passed": 1, "failed": 0, "unverified": 0},
    }


def test_missing_benchmark_gold_is_unverified():
    prompts = [{"id": "item", "set": "bench", "paradigm": "milp", "answer": None}]
    answers = {("bench", "milp", "item"): INFEASIBLE_ANSWER}
    assert score(prompts, answers) == {"bench": {"passed": 0, "failed": 0, "unverified": 1}}


def test_limited_held_out_sample_prefers_paired_problem_ids_and_one_variant():
    common = {
        "family": "knapsack",
        "source": "generated",
        "objective": "max_value",
        "constraints": [],
        "instances": [],
        "prompt": [{"role": "system", "content": "solver"}, {"role": "user", "content": "pack"}],
    }
    rows = [
        {**common, "problem_id": problem_id, "paradigm": paradigm, "variant": variant}
        for problem_id, paradigm, variant in (
            ("milp-only", "milp", 0),
            ("cp-only", "cp", 0),
            ("paired", "milp", 1),
            ("paired", "milp", 0),
            ("paired", "cp", 0),
        )
    ]
    prompts = held_out_prompts(rows, per_family=1)
    assert len(held_out_prompts(rows)) == 5
    assert len(prompts) == 2
    assert {row["id"] for row in prompts} == {"paired/0"}
    assert {row["paradigm"] for row in prompts} == {"cp", "milp"}


@pytest.mark.parametrize(
    ("text", "answer", "outcome"),
    [
        (_optimal(66.3684), 66.37, "passed"),
        (_optimal(66.3), 66.37, "failed"),
        (INFEASIBLE_ANSWER, 1.0, "failed"),
        (_answer("raise ValueError('x')"), 1.0, "failed"),
        (_answer("return {'status': 'optimal', 'objective': 'many', 'solution': None}"), 1.0, "failed"),
    ],
)
def test_score_benchmark(text, answer, outcome):
    code = text.split("<MODEL>")[1].removesuffix("</MODEL>")
    assert score_benchmark(code, answer) == outcome


def test_score_counts_missing_and_wrong_answers_as_not_passed(con):
    prompts = [
        {"id": "b1", "set": "bench", "paradigm": "milp", "answer": 5.0},
        {"id": "b2", "set": "bench", "paradigm": "milp", "answer": 5.0},
        {"id": "b3", "set": "bench", "paradigm": "milp", "answer": 5.0},
        {"id": "knapsack-s1-00000", "set": "gen", "paradigm": "milp", "family": "knapsack", "spec": ["max_value", []]},
        {"id": "knapsack-s1-00001", "set": "gen", "paradigm": "milp", "family": "knapsack", "spec": ["max_value", []]},
    ]
    right_knapsack = _answer("return {'status': 'optimal', 'objective': 4, 'solution': {'take': [0, 1]}}")
    answers = index_answers(
        prompts,
        [
            {"id": "b1", "text": _optimal(5.0)},
            {"id": "b2", "text": _optimal(6.0)},
            {"id": "knapsack-s1-00000", "text": right_knapsack},
            {"id": "knapsack-s1-00001", "text": right_knapsack.replace("'objective': 4", "'objective': 7")},
        ],
    )
    assert score(prompts, answers, con) == {
        "bench": {"passed": 1, "failed": 2, "unverified": 0},
        "gen": {"passed": 1, "failed": 1, "unverified": 0},
    }


def test_legacy_answers_preserve_both_paradigms_for_one_problem():
    prompts = [
        {"id": "paired", "set": "generated_milp", "paradigm": "milp"},
        {"id": "paired", "set": "generated_cp", "paradigm": "cp"},
    ]
    rows = [{"id": "paired", "text": "milp response"}, {"id": "paired", "text": "cp response"}]
    assert index_answers(prompts, rows) == {
        ("generated_milp", "milp", "paired"): "milp response",
        ("generated_cp", "cp", "paired"): "cp response",
    }
    with pytest.raises(ValueError, match="original complete prompt order"):
        index_answers(prompts, rows[:1])


def test_qualified_answers_accept_reordered_rows_and_reject_duplicates():
    prompts = [
        {"id": "paired", "set": "generated_milp", "paradigm": "milp"},
        {"id": "paired", "set": "generated_cp", "paradigm": "cp"},
    ]
    rows = [{**prompt, "text": prompt["paradigm"]} for prompt in reversed(prompts)]
    assert index_answers(prompts, rows) == {
        ("generated_milp", "milp", "paired"): "milp",
        ("generated_cp", "cp", "paired"): "cp",
    }
    with pytest.raises(ValueError, match="duplicate prompt keys"):
        index_answers(prompts, rows + rows[:1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
