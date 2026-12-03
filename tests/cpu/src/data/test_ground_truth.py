import pytest

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import OPTIMAL, Result, Spec
from src.data.ground_truth import ReferenceDisagreement, solve_instance

DATA = {"n_agents": 2, "n_tasks": 3, "cost": [[1, 5, 2], [4, 1, 3]]}
SPEC = Spec("min_cost", ())


def test_agreeing_models_return_the_optimum():
    assert solve_instance(AssignmentFamily(), DATA, SPEC).objective == 4


@pytest.mark.parametrize("method", ["solve_milp", "solve_cp", "solve_brute_force"])
def test_any_disagreement_raises(monkeypatch, method):
    family = AssignmentFamily()
    monkeypatch.setattr(family, method, lambda data, spec: Result(OPTIMAL, 999, {"assign": [0, 0, 0]}))
    with pytest.raises(ReferenceDisagreement):
        solve_instance(family, DATA, SPEC)


def test_reference_solution_failing_the_checker_raises(monkeypatch):
    family = AssignmentFamily()
    wrong = Result(OPTIMAL, 4, {"assign": [1, 1, 1]})
    monkeypatch.setattr(family, "solve_milp", lambda data, spec: wrong)
    monkeypatch.setattr(family, "solve_cp", lambda data, spec: wrong)
    monkeypatch.setattr(family, "can_brute_force", lambda data: False)
    with pytest.raises(ReferenceDisagreement, match="checker"):
        solve_instance(family, DATA, SPEC)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
