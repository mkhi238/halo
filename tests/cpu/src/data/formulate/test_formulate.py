import duckdb
import pytest
import yaml

from src.data.formulate.formulate import FEWSHOT_DIR, _pending, extract_code, fewshot_messages
from src.data.formulate.score_candidate import run_candidate
from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.paradigms import PARADIGMS
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem
from src.data.problem_samples.sample_store import ensure_problem_samples

PROBLEM = Problem("assignment", Spec("min_cost", ()), (Instance({"n_agents": 1}, Result(OPTIMAL, 7, {"assign": [0]})),))


def test_extract_code():
    answer = "<PARADIGM>MILP</PARADIGM>\n<MODEL>\n```python\ndef solve(data):\n    return 1\n```\n</MODEL>"
    assert extract_code(answer, "milp") == "def solve(data):\n    return 1"
    assert extract_code(answer, "cp") is None
    assert extract_code("def solve(data): ...", "milp") is None


def test_every_paradigm_has_fewshot_examples():
    for paradigm in PARADIGMS:
        messages = fewshot_messages(paradigm)
        assert len(messages) >= 4
        assert [m["role"] for m in messages[:2]] == ["user", "assistant"]


@pytest.mark.parametrize("paradigm", ["milp", "cp", "maxsat"])
def test_fewshot_answers_run_and_reach_the_stated_optimum(paradigm):
    examples = yaml.safe_load((FEWSHOT_DIR / f"{paradigm}.yaml").read_text())
    assert examples
    for example in examples:
        code = extract_code(example["answer"], paradigm)
        assert code is not None
        (result,) = run_candidate(code, [example["data"]]).results
        assert result["ok"]["status"] == example["expected"]["status"]
        assert result["ok"]["objective"] == example["expected"]["objective"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_variant_formulated_in_one_paradigm_is_pending_in_another():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    write_problem(con, "assignment-s1-00000", PROBLEM)
    con.execute(
        "INSERT INTO problem_samples.descriptions (problem_id, variant, setting, style, model, text)"
        " VALUES ('assignment-s1-00000', 0, 's', 'st', 'm', 'text')"
    )
    con.execute(
        "INSERT INTO problem_samples.candidates (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome)"
        " VALUES ('c0', 'assignment-s1-00000', 0, 'milp', 0, 'm', 'code', 'passed')"
    )
    assert _pending(con, "milp", 10) == []
    assert [row[:2] for row in _pending(con, "cp", 10)] == [("assignment-s1-00000", 0)]
