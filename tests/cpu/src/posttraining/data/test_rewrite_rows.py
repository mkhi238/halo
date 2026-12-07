import json

from src.data.formulate.response_format import extract_code, format_answer
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.posttraining.data import rewrite_rows


def test_unround_changes_only_the_objective_and_keeps_comments():
    code = (
        "def solve(data):\n"
        "    # keep me\n"
        "    take = [int(round(v)) for v in result.x]\n"
        "    best = int(round(-result.fun))\n"
        '    return {"objective": round(result.fun, 6), "solution": {"n": round(data["n"])}, "other": best}\n'
    )
    assert rewrite_rows.unround(code) == code.replace("int(round(-result.fun))", "float(-result.fun)").replace(
        "round(result.fun, 6)", "float(result.fun)"
    )


def test_unround_covers_a_rounded_variable_in_the_objective_key():
    code = 'def solve(data):\n    return {"objective": round(total), "solution": None}\n'
    assert '"objective": float(total)' in rewrite_rows.unround(code)


def _row(code, problem_id):
    return {
        "sample_id": f"milp/{problem_id}/0",
        "problem_id": problem_id,
        "family": "knapsack",
        "paradigm": "milp",
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "Pack.\n\nRequested paradigm: MILP. r\nx"},
            {"role": "assistant", "content": format_answer("milp", code)},
        ],
    }


def test_a_rewrite_the_grader_rejects_falls_back_to_the_original(monkeypatch):
    code = 'def solve(data):\n    return {"objective": round(total), "solution": None}\n'
    problem_id = next(f"p{index}" for index in range(50) if not rewrite_rows.is_inlined(f"p{index}"))
    monkeypatch.setattr(rewrite_rows, "score_candidate", lambda *args: type("V", (), {"outcome": "failed"}))
    row = _row(code, problem_id)

    assert rewrite_rows.rewrite_row(row, Spec("max_value", ()), (Instance({}, Result("optimal", 1, None)),)) == (
        row,
        "unchanged",
    )

    monkeypatch.setattr(rewrite_rows, "score_candidate", lambda *args: type("V", (), {"outcome": "passed"}))
    rewritten, kind = rewrite_rows.rewrite_row(row, Spec("max_value", ()), (Instance({}, Result("optimal", 1, None)),))
    assert kind == "unrounded" and "float(total)" in extract_code(rewritten["prompt"][-1]["content"], "milp")


def test_about_half_of_all_problems_are_inlined():
    share = sum(rewrite_rows.is_inlined(f"problem-{index}") for index in range(2000)) / 2000
    assert 0.45 < share < 0.55


def test_pilot_sample_covers_every_group_and_takes_one_wording_per_problem():
    rows = [
        {
            "sample_id": f"{paradigm}/{family}{n}/{v}",
            "family": family,
            "paradigm": paradigm,
            "problem_id": f"{family}{n}",
        }
        for family in ("knapsack", "assignment")
        for paradigm in ("milp", "cp")
        for n in range(3)
        for v in range(2)
    ]
    picked = rewrite_rows.spread_sample(rows, 8)

    assert len({(row["family"], row["paradigm"]) for row in picked[:4]}) == 4
    assert len({(row["problem_id"], row["paradigm"]) for row in picked}) == 8
    assert json.dumps(picked) == json.dumps(rewrite_rows.spread_sample(rows[::-1], 8))
