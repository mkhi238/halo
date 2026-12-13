import json

import pytest

from src.data.formulate.response_format import SFT_SYSTEM_PROMPT, numbers_in_text_request
from src.data.generation import native_optmath as mod
from src.data.generation.native_optmath import (
    build_messages,
    clean_question,
    collect_candidates,
    format_sft_row,
    load_done_ids,
    matches_gold,
    parse_and_validate,
    translate_row,
)
from src.data.llm.llm import Reply
from src.eval.benchmark_overlap import DescriptionIndex

VALID_MARKDOWN = """**Variables**
- $x_0, x_1 \\ge 0$: continuous quantities of product A and product B.

**Objective**
- Maximize $3 x_0 + 5 x_1$.

**Constraints**
- $x_0 + 2 x_1 \\le 10$
- $2 x_0 + x_1 \\le 8$"""

VALID_CODE = '''import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def solve(question):
    """We model two continuous production quantities x0 and x1 to maximize linear profit subject to two resource
    capacity limits. Because scipy.optimize.milp minimizes, we negate the objective coefficients, solve with HiGHS,
    check feasibility, and negate the optimal value back to return the exact profit."""
    c = np.array([-3.0, -5.0])
    A = np.array([[1.0, 2.0], [2.0, 1.0]])
    constraints = LinearConstraint(A, [-np.inf, -np.inf], [10.0, 8.0])
    result = milp(c=c, integrality=np.zeros(2), bounds=Bounds(0.0, np.inf), constraints=constraints)
    if not result.success:
        return {"status": "infeasible", "objective": None, "solution": None}
    return {"status": "optimal", "objective": float(-result.fun), "solution": None}
'''

VALID_REPLY = f"{VALID_MARKDOWN}\n\n<PARADIGM>MILP</PARADIGM>\n<MODEL>{VALID_CODE}</MODEL>"


def test_clean_question_strips_leading_question_header():
    assert clean_question("# Question:\n\nMaximize profit.") == "Maximize profit."
    assert clean_question("# question:Minimize cost.") == "Minimize cost."
    assert clean_question("Plain statement.") == "Plain statement."
    assert clean_question("Minimize cost.\n\n# Note:\n- import gurobipy as gp") == "Minimize cost."


def test_build_messages_includes_question_reference_and_gold_answer():
    messages = build_messages("Make chairs.", "import gurobipy", 42.5)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "Make chairs." in messages[1]["content"]
    assert "import gurobipy" in messages[1]["content"]
    assert "42.5" in messages[1]["content"]


def test_parse_and_validate_accepts_clean_translation():
    markdown, code, flaw = parse_and_validate(VALID_REPLY)
    assert flaw is None
    assert markdown == VALID_MARKDOWN
    assert "def solve(question):" in code


@pytest.mark.parametrize(
    ("bad_reply", "expected"),
    [
        ("no tags here", "missing <PARADIGM>"),
        ("<PARADIGM>MILP</PARADIGM><MODEL>x=1</MODEL>", "empty markdown"),
        (
            f"**Variables**\n- x\n\n<PARADIGM>MILP</PARADIGM>\n<MODEL>{VALID_CODE}</MODEL>",
            "markdown flaws",
        ),
        (
            f"{VALID_MARKDOWN}\n```python\nx=1\n```\n<PARADIGM>MILP</PARADIGM>\n<MODEL>{VALID_CODE}</MODEL>",
            "markdown flaws",
        ),
        (
            VALID_REPLY.replace("float(-result.fun)", "round(-result.fun)"),
            "round",
        ),
        (
            VALID_REPLY.replace("    c = np.array", '    data = {"c": [3, 5]}\n    c = np.array'),
            "data = {...}",
        ),
        (
            VALID_REPLY.replace("[-np.inf, -np.inf]", "[np.inf, -np.inf]"),
            "positive np.inf",
        ),
        (
            VALID_REPLY.replace("def solve(question):", "def solve(question):\n    _ = question"),
            "analysis docstring",
        ),
        (
            VALID_REPLY.replace("import numpy as np", "import gurobipy\nimport numpy as np"),
            "gurobipy",
        ),
    ],
)
def test_parse_and_validate_rejects_hygiene_and_format_flaws(bad_reply, expected):
    markdown, code, flaw = parse_and_validate(bad_reply)
    assert markdown is None and code is None
    assert flaw is not None and expected in flaw


def test_matches_gold_respects_eval_tolerance():
    assert matches_gold({"ok": {"status": "optimal", "objective": 26.0, "solution": None}}, 26.0)
    assert matches_gold({"ok": {"status": "optimal", "objective": 26.002, "solution": None}}, 26.0)
    assert not matches_gold({"ok": {"status": "optimal", "objective": 26.5, "solution": None}}, 26.0)
    assert not matches_gold({"ok": {"status": "infeasible", "objective": None, "solution": None}}, 26.0)
    assert not matches_gold({"ok": {"status": "optimal", "objective": float("nan"), "solution": None}}, 26.0)


def test_collect_candidates_deduplicates_against_benchmarks_and_done_ids(tmp_path):
    source = tmp_path / "optmath.jsonl"
    bench_text = "A logistics company ships steel coils from three depots to four factories minimizing freight cost."
    clean_text = "A bakery bakes sourdough loaves and croissants using flour and butter to maximize daily revenue."
    rows = [
        {"input": f"# Question:\n{bench_text}", "output": "gurobipy code", "answer": 100.0},
        {"input": f"# Question:\n{clean_text}", "output": "gurobipy code", "answer": 250.0},
        {"input": f"# Question:\n{clean_text} Extra.", "output": "gurobipy code", "answer": 300.0},
        {"input": "Too short invalid answer", "output": "gurobipy code", "answer": "not-a-number"},
        {"input": "x" * 200, "output": "gurobipy code", "answer": 5.0},
    ]
    source.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    index = DescriptionIndex()
    index.add(bench_text, "industryor-001")

    candidates, stats = collect_candidates(source, index, done={"native_optmath-2"}, max_question_chars=150)
    assert stats == {"scanned": 5, "done": 1, "invalid": 1, "too_long": 1, "overlap": 1, "eligible": 1}
    assert len(candidates) == 1
    assert candidates[0][0] == 1
    assert candidates[0][1] == clean_text
    assert candidates[0][3] == 250.0


def test_format_sft_row_matches_sft_contract():
    row = format_sft_row(7, "Make chairs.", VALID_MARKDOWN, VALID_CODE, 26.0)
    assert row["problem_id"] == "native_optmath-7"
    assert row["numbers_in_text"] is True
    assert row["true_optimum"] == 26.0
    assert row["prompt"][0] == {"role": "system", "content": SFT_SYSTEM_PROMPT}
    assert row["prompt"][1] == {"role": "user", "content": numbers_in_text_request("milp", "Make chairs.")}
    assert row["prompt"][2]["role"] == "assistant"
    assert "<PARADIGM>MILP</PARADIGM>" in row["prompt"][2]["content"]


def test_translate_row_verifies_in_sandbox_without_real_llm(monkeypatch):
    def fake_chat(provider, model, messages, **kwargs):
        return Reply(VALID_REPLY, 100, 200, 0.001, "stop")

    monkeypatch.setattr(mod, "chat", fake_chat)
    # Optimal solution to max 3*x0 + 5*x1 s.t. x0 + 2*x1 <= 10, 2*x0 + x1 <= 8 is x0=2, x1=4 -> 26.0
    row = translate_row(0, "Maximize 3x0 + 5x1.", "gurobi ref", 26.0, "openrouter", "fake-model")
    assert row is not None
    assert row["true_optimum"] == 26.0
    wrong = translate_row(0, "Maximize 3x0 + 5x1.", "gurobi ref", 999.0, "openrouter", "fake-model")
    assert wrong is None


def test_load_done_ids_reads_existing_jsonl(tmp_path):
    out = tmp_path / "out.jsonl"
    assert load_done_ids(out) == set()
    out.write_text('{"problem_id": "native_optmath-1"}\n{"problem_id": "native_optmath-9"}\n', encoding="utf-8")
    assert load_done_ids(out) == {"native_optmath-1", "native_optmath-9"}
