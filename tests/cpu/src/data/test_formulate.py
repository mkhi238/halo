import pytest
import yaml

from src.data.formulate import FEWSHOT_DIR, extract_code, fewshot_messages
from src.data.problem_store import PARADIGMS
from src.data.solve import run_candidate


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
        (result,) = run_candidate(code, [example["data"]])
        assert result["ok"]["status"] == example["expected"]["status"]
        assert result["ok"]["objective"] == example["expected"]["objective"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
