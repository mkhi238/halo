import pytest

from src.posttraining.sft.test_scores import grade, stated_values, summarize

HEADINGS = "**Variables**\n- x\n**Objective**\n- max\n**Constraints**\n- x <= 3\n\n"
CP_CODE = """from ortools.sat.python import cp_model


def solve(question):
    model = cp_model.CpModel()
    x = model.NewIntVar(0, 3, "x")
    model.Maximize(x)
    solver = cp_model.CpSolver()
    solver.Solve(model)
    return {"status": "optimal", "objective": solver.ObjectiveValue(), "solution": None}
"""


QUESTION = 'Pick x up to cap.\n\nValues:\n- `cap` = 3\n- `shared` = {"limit": [1, 2]}\n'
KEYED_CODE = CP_CODE.replace("(question)", "(data)").replace("0, 3,", "0, data['cap'],")


def row(paradigm="cp", optimum=3.0):
    return {
        "sample_id": f"{paradigm}/knapsack-1/data",
        "family": "knapsack",
        "paradigm": paradigm,
        "true_optimum": optimum,
        "prompt": [{"role": "system", "content": ""}, {"role": "user", "content": QUESTION}],
    }


def answer(text, finish="stop"):
    return {"text": text, "finish_reason": finish, "completion_tokens": 40}


def test_a_correct_answer_passes_and_every_behaviour_holds():
    verdict = grade(row(), answer(f"{HEADINGS}<PARADIGM>CP</PARADIGM>\n<MODEL>{CP_CODE}</MODEL>"))

    assert verdict.passed and verdict.ran and verdict.optimal_status
    assert verdict.has_headings and verdict.has_tags and verdict.right_paradigm
    assert not verdict.truncated and verdict.reason is None


def test_a_wrong_objective_runs_but_fails():
    verdict = grade(row(optimum=4.0), answer(f"<PARADIGM>CP</PARADIGM>\n<MODEL>{CP_CODE}</MODEL>"))

    assert verdict.ran and verdict.optimal_status and not verdict.passed
    assert not verdict.has_headings
    assert verdict.reason == "objective 3.0, expected 4.0"


def test_an_answer_in_another_paradigm_is_not_run():
    verdict = grade(row(), answer(f"{HEADINGS}<PARADIGM>MILP</PARADIGM>\n<MODEL>{CP_CODE}</MODEL>"))

    assert verdict.has_tags and not verdict.right_paradigm and not verdict.ran and not verdict.passed


def test_a_cut_off_answer_counts_as_truncated_without_tags():
    verdict = grade(row(), answer(HEADINGS, finish="length"))

    assert verdict.truncated and not verdict.has_tags and not verdict.passed


def test_code_that_raises_did_not_run():
    verdict = grade(
        row(), answer("<PARADIGM>CP</PARADIGM>\n<MODEL>def solve(question):\n    raise KeyError('n')</MODEL>")
    )

    assert not verdict.ran and not verdict.passed and "error" in verdict.reason
    assert not verdict.passed_with_values


def test_stated_values_parses_each_named_value_as_json():
    assert stated_values(QUESTION) == {"cap": 3, "shared": {"limit": [1, 2]}}


def test_stated_values_refuses_a_statement_without_values():
    with pytest.raises(ValueError, match="Values"):
        stated_values("Pick x.")


def test_code_reading_values_by_name_fails_the_contract_but_passes_with_values():
    verdict = grade(row(), answer(f"{HEADINGS}<PARADIGM>CP</PARADIGM>\n<MODEL>{KEYED_CODE}</MODEL>"))

    assert not verdict.ran and not verdict.passed and "KeyError" in verdict.reason
    assert verdict.passed_with_values


def test_a_contract_pass_also_counts_with_values():
    verdict = grade(row(), answer(f"{HEADINGS}<PARADIGM>CP</PARADIGM>\n<MODEL>{CP_CODE}</MODEL>"))

    assert verdict.passed and verdict.passed_with_values


def test_native_prose_row_without_values_block_grades_crash_cleanly():
    native = {
        **row(),
        "prompt": [{"role": "system", "content": ""}, {"role": "user", "content": "Pick integer x at most 3."}],
    }
    verdict = grade(
        native, answer("<PARADIGM>CP</PARADIGM>\n<MODEL>def solve(question):\n    raise KeyError('n')</MODEL>")
    )

    assert not verdict.ran and not verdict.passed and not verdict.passed_with_values and "KeyError" in verdict.reason


def test_summarize_counts_and_splits_pass_rates_by_paradigm_and_family():
    good = grade(row(), answer(f"{HEADINGS}<PARADIGM>CP</PARADIGM>\n<MODEL>{CP_CODE}</MODEL>"))
    bad = grade(row("milp"), answer("no answer"))

    metrics = summarize([good, bad])

    assert metrics["test/num_passed"] == 1 and metrics["test/num_rows"] == 2
    assert metrics["test/num_passed_with_values"] == 1
    assert metrics["test/passed_rate"] == pytest.approx(0.5)
    assert metrics["test/has_headings_rate"] == pytest.approx(0.5)
    assert metrics["test/paradigm/cp_pass_rate"] == 1.0 and metrics["test/paradigm/milp_pass_rate"] == 0.0
    assert metrics["test/family/knapsack_pass_rate"] == pytest.approx(0.5)
    assert metrics["test/mean_completion_tokens"] == 40
