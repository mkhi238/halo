import pytest

from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms import brute_force, cp, milp
from src.data.paradigms.ground_truth import ReferenceDisagreement, solve_instance
from src.data.paradigms.solver_status import OPTIMAL

DATA = {"n_agents": 2, "n_tasks": 3, "cost": [[1, 5, 2], [4, 1, 3]]}
SPEC = Spec("min_cost", ())


def test_agreeing_models_return_the_optimum():
    assert solve_instance("assignment", DATA, SPEC).objective == 4


@pytest.mark.parametrize("solvers", [milp.SOLVERS, cp.SOLVERS, brute_force.SOLVERS])
def test_any_disagreement_raises(monkeypatch, solvers):
    monkeypatch.setitem(solvers, "assignment", lambda data, spec: Result(OPTIMAL, 999, {"assign": [0, 0, 0]}))
    with pytest.raises(ReferenceDisagreement):
        solve_instance("assignment", DATA, SPEC)


def test_reference_solution_failing_the_checker_raises(monkeypatch):
    wrong = Result(OPTIMAL, 4, {"assign": [1, 1, 1]})
    monkeypatch.setitem(milp.SOLVERS, "assignment", lambda data, spec: wrong)
    monkeypatch.setitem(cp.SOLVERS, "assignment", lambda data, spec: wrong)
    monkeypatch.setitem(brute_force.CAN_SOLVE, "assignment", lambda data: False)
    with pytest.raises(ReferenceDisagreement, match="checker"):
        solve_instance("assignment", DATA, SPEC)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
