import pytest

from src.data.formulate.response_format import extract_code, format_answer
from src.data.formulate.score_candidate import run_candidate
from src.data.generate_problem_framework.problem_types import Instance, Result
from src.posttraining.data.inline_numbers import inline_code, inline_row, render_values, spread_sample

DATA = {"capacity": 7, "value": [3, 4], "grid": [[1, 2], [3, 4]], "shared": {"k": 2, "group": []}, "limit": None}
CODE = (
    "def solve(data):\n"
    "    # keep this comment\n"
    "    return {'status': 'optimal', 'objective': data['capacity'] + sum(data['value']), 'solution': data['limit']}\n"
)


def _row(sample_id="milp/p0/0", family="knapsack", paradigm="milp", problem_id="p0"):
    return {
        "sample_id": sample_id,
        "family": family,
        "paradigm": paradigm,
        "problem_id": problem_id,
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "Pack the bag.\n\nRequested paradigm: MILP. rules\nold data instruction"},
            {"role": "assistant", "content": format_answer(paradigm, CODE)},
        ],
    }


def test_every_value_appears_in_the_statement():
    assert render_values(DATA).splitlines() == [
        "### Values",
        "- `capacity`: 7",
        "- `value`: [3, 4]",
        "- `grid`:",
        "  - row 0: [1, 2]",
        "  - row 1: [3, 4]",
        "- `shared`:",
        "  - `k`: 2",
        "  - `group`: []",
        "- `limit`: null",
    ]


def test_inlined_code_solves_from_its_own_numbers_and_ignores_the_argument():
    code = inline_code(CODE, DATA)

    assert run_candidate(code, [{"question": "text"}]).results == [
        {"ok": {"status": "optimal", "objective": 14, "solution": None}}
    ]
    assert "# keep this comment" in code


def test_inlined_row_replaces_the_data_instruction_with_the_inline_one():
    row = inline_row(_row(), Instance(DATA, Result("optimal", 14, None)))
    request, answer = row["prompt"][1]["content"], row["prompt"][2]["content"]

    assert request.startswith("Pack the bag.\n\n### Values\n- `capacity`: 7")
    assert "All numbers are in the statement." in request and "old data instruction" not in request
    assert "'capacity': 7," in extract_code(answer, "milp")
    assert row["sample_id"] == "inline/milp/p0/0"


def test_code_without_solve_is_refused():
    with pytest.raises(ValueError, match="no solve"):
        inline_code("x = 1\n", DATA)


def test_pilot_sample_covers_every_group_and_takes_one_wording_per_problem():
    rows = [
        _row(f"{paradigm}/{family}{problem}/{variant}", family, paradigm, f"{family}{problem}")
        for family in ("knapsack", "assignment")
        for paradigm in ("milp", "cp")
        for problem in range(3)
        for variant in range(2)
    ]

    picked = spread_sample(rows, 8)

    assert {(row["family"], row["paradigm"]) for row in picked[:4]} == {
        (family, paradigm) for family in ("knapsack", "assignment") for paradigm in ("milp", "cp")
    }
    assert len({(row["problem_id"], row["paradigm"]) for row in picked}) == 8
