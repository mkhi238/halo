import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Spec
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

NAME = "unit_commitment"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
PLAN = [[20, 30, 20], [0, 0, 0]]
TWO_STARTS = [[20, 0, 20], [0, 30, 0]]
BOTH_ON = [[10, 15, 10], [10, 15, 10]]


def _data(**extra):
    return {
        "n_units": 2,
        "n_periods": 3,
        "min_output": [10, 10],
        "max_output": [30, 30],
        "demand": [20, 30, 20],
        **extra,
    }


def test_check_objectives():
    costs = {"fixed_cost": [5, 7], "unit_cost": [1, 2], "startup_cost": [100, 50]}
    assert CHECKERS[NAME](_data(**costs), Spec("min_cost", ()), {"output": PLAN}) == 15 + 70 + 100
    assert CHECKERS[NAME](_data(), Spec("min_startups", ()), {"output": TWO_STARTS}) == 3
    assert CHECKERS[NAME](_data(), Spec("min_units_on", ()), {"output": BOTH_ON}) == 6


def test_check_rejects_broken_dispatches():
    short, below_min, fractional = [[20, 20, 20], [0, 0, 0]], [[5, 30, 20], [15, 0, 0]], [[20.0, 30, 20], [0, 0, 0]]
    for bad in (short, below_min, fractional, [[20, 30, 20]], [[31, 30, 20], [0, 0, 0]]):
        assert CHECKERS[NAME](_data(), Spec("min_startups", ()), {"output": bad}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "broken", "satisfying"),
    [
        ("reserve", {"reserve": [15, 0, 0]}, PLAN, [[10, 30, 20], [10, 0, 0]]),
        ("ramp", {"ramp": [15, 15]}, PLAN, BOTH_ON),
        ("must_run", {"must_run": [1]}, PLAN, BOTH_ON),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, broken, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_startups", (constraint,)), {"output": broken}) is None
    assert CHECKERS[NAME](data, Spec("min_startups", (constraint,)), {"output": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_startups", ()), {"output": broken}) is not None


def test_every_field_is_described():
    rng = np.random.default_rng(0)
    for objective in INFO.objectives:
        data = NUMBERS.sample(rng, Spec(objective, INFO.constraints), NUMBERS.sample_size(rng, tiny=True), True)
        assert set(data) <= set(INFO.field_text)


def test_reference_models_agree_and_their_solutions_check(subtests):
    rng = np.random.default_rng(0)
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    specs += [Spec(o, INFO.constraints) for o in INFO.objectives]
    for spec in specs:
        for feasible in (True, False) if NUMBERS.supports_infeasible(spec) else (True,):
            with subtests.test(spec=spec, feasible=feasible):
                for tiny in (True, False):
                    data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=tiny), feasible)
                    milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
                    assert milp.status == cp.status == (OPTIMAL if feasible else INFEASIBLE)
                    assert milp.objective == cp.objective
                    for solved in (milp, cp):
                        if solved.status == OPTIMAL:
                            assert CHECKERS[NAME](data, spec, solved.solution) == solved.objective


def test_generated_problems_bind(subtests):
    for seed in range(3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), INFO, tiny=True)
            assert problem.family == INFO.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
