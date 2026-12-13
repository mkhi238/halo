import pytest

from src.data.formulate.response_format import (
    extract_code,
    format_answer,
    milp_code_flaw,
    numbers_in_text_flaw,
    numbers_in_text_request,
    stated_numbers,
    unround,
    with_data_literal,
    without_solution,
)

READS_DATA = '''import numpy as np


def solve(data):
    """Pick the cheapest item."""
    cost = np.array(data["cost"])
    return {"status": "optimal", "objective": float(cost.min() * data["scale"]), "solution": None}
'''
WIDE_DATA = {"cost": list(range(40, 10, -1)), "scale": 3, "grid": [[1, 2], [3, 4]]}


def _run(code, argument):
    scope = {}
    exec(code, scope)
    return scope["solve"](argument)


def test_extract_code_requires_the_requested_paradigm_and_strips_fences():
    text = "<PARADIGM>CP</PARADIGM><MODEL>```python\ndef solve(data):\n    return {}\n```</MODEL>"
    assert extract_code(text, "cp") == "def solve(data):\n    return {}"
    assert extract_code(text, "milp") is None


def test_format_answer_reads_back_through_extract_code():
    code = "def solve(data):\n    return {}"
    text = format_answer("maxsat", code)
    assert text == f"<PARADIGM>MAXSAT</PARADIGM>\n<MODEL>{code}</MODEL>"
    assert extract_code(text, "maxsat") == code
    assert extract_code(text, "milp") is None


ANALYSIS = '    """' + " ".join(["word"] * 30) + '"""\n'


def test_numbers_in_text_request_is_worded_as_the_benchmarks_are_asked():
    assert numbers_in_text_request("milp", "Make chairs.").endswith(
        "Requested paradigm: MILP. Write a MILP with numpy and scipy.optimize.milp (HiGHS) only; no other solver or "
        "modeling library.\nAll numbers are in the statement. The function receives a dictionary with the key "
        "'question' containing that statement. Return the solution as None."
    )


@pytest.mark.parametrize(
    ("body", "flaw"),
    [
        (ANALYSIS + "    return {'status': 'optimal', 'objective': 3, 'solution': None}\n", None),
        ("    return {'status': 'optimal', 'objective': 3, 'solution': None}\n", "analysis docstring"),
        (ANALYSIS + "    data = {'question': 'x'}\n    return None\n", "reads or reassigns its argument"),
        (ANALYSIS + "    return len(data['question'])\n", "reads or reassigns its argument"),
    ],
)
def test_numbers_in_text_flaw(body, flaw):
    found = numbers_in_text_flaw("def solve(data):\n" + body)
    assert found is None if flaw is None else flaw in found


def test_parsing_the_statement_with_re_is_a_flaw():
    assert "re" in numbers_in_text_flaw("import re\n\ndef solve(data):\n" + ANALYSIS + "    return None\n")
    assert "syntax error" in numbers_in_text_flaw("def solve(data):\n    x = 'open\n")


def test_the_data_literal_answer_gives_the_original_result_without_reading_its_argument():
    converted = with_data_literal(READS_DATA, WIDE_DATA)
    assert _run(converted, {"question": "text"}) == _run(READS_DATA, WIDE_DATA)
    assert _run(converted, None) == _run(READS_DATA, WIDE_DATA)
    assert numbers_in_text_flaw(converted) == "solve does not open with an analysis docstring of at least 30 words"


def test_a_solve_with_its_body_on_the_header_line_cannot_take_the_data_literal():
    with pytest.raises(ValueError, match="own"):
        with_data_literal("def solve(data): return data", {"a": 1})


def test_the_stated_numbers_carry_every_value_of_the_data():
    text = stated_numbers("Pick the cheapest item.", WIDE_DATA)
    assert text.startswith("Pick the cheapest item.\n\nValues:\n")
    assert "- `cost` = [40, 39" in text
    assert "- `grid` = [[1, 2], [3, 4]]" in text


def test_a_solution_holding_its_own_solution_key_is_replaced_whole():
    code = 'def solve(data):\n    return {"status": "optimal", "solution": {"solution": [1, 2], "x": 3}}\n'
    assert without_solution(code) == 'def solve(data):\n    return {"status": "optimal", "solution": None}\n'


CLEAN_MILP = """import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def solve(question):
    c = np.array([3.0, 5.0])
    A = np.array([[1.0, 2.0], [2.0, 1.0]])
    lower = [-np.inf, 4.0]
    upper = [10.0, np.inf]
    result = milp(c=c, integrality=np.ones(2), bounds=Bounds(0, np.inf), constraints=LinearConstraint(A, lower, upper))
    if not result.success:
        return {"status": "infeasible", "objective": None, "solution": None}
    return {"status": "optimal", "objective": float(result.fun), "solution": None}
"""


def test_milp_code_flaw_accepts_clean_scipy_milp_code():
    assert milp_code_flaw(CLEAN_MILP) is None


@pytest.mark.parametrize(
    ("bad_code", "expected"),
    [
        ("def solve(question):\n    x = (\n", "syntax error"),
        (
            CLEAN_MILP.replace("float(result.fun)", "round(result.fun)"),
            "round",
        ),
        (
            CLEAN_MILP.replace("float(result.fun)", "int(result.fun)"),
            "int",
        ),
        (
            CLEAN_MILP.replace("float(result.fun)", "float(round(obj))"),
            "round()",
        ),
        (
            CLEAN_MILP.replace("    c = np.array", '    data = {"c": [3.0, 5.0]}\n    c = np.array'),
            "data = {...}",
        ),
        (
            CLEAN_MILP.replace("lower = [-np.inf, 4.0]", "lower = [np.inf, 4.0]"),
            "positive np.inf",
        ),
        (
            CLEAN_MILP.replace("LinearConstraint(A, lower, upper)", "LinearConstraint(A, [np.inf, 4.0], upper)"),
            "positive np.inf",
        ),
        (
            CLEAN_MILP.replace("lower = [-np.inf, 4.0]", "lower = [np.array([-np.inf, 4.0])]"),
            "np.array()",
        ),
        (
            CLEAN_MILP.replace("upper = [10.0, np.inf]", "upper = [np.array([10.0]), np.inf]"),
            "np.array()",
        ),
    ],
)
def test_milp_code_flaw_catches_known_bad_patterns(bad_code, expected):
    flaw = milp_code_flaw(bad_code)
    assert flaw is not None and expected in flaw


def test_unround_changes_only_the_objective_and_keeps_comments():
    code = (
        "def solve(data):\n"
        "    # keep me\n"
        "    take = [int(round(v)) for v in result.x]\n"
        "    best = int(round(-result.fun))\n"
        '    return {"objective": round(result.fun, 6), "solution": {"n": round(data["n"])}, "other": best}\n'
    )
    assert unround(code) == code.replace("int(round(-result.fun))", "float(-result.fun)").replace(
        "round(result.fun, 6)", "float(result.fun)"
    )


def test_unround_covers_a_rounded_variable_in_the_objective_key():
    code = 'def solve(data):\n    return {"objective": round(total), "solution": None}\n'
    assert '"objective": float(total)' in unround(code)
