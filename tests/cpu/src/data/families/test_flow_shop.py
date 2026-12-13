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

NAME = "flow_shop"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
PLAN = [[0, 2], [2, 5]]
JOB_1_FIRST = [[1, 3], [0, 1]]


def _data(**extra):
    return {"n_jobs": 2, "n_machines": 2, "processing": [[2, 3], [1, 2]], **extra}


def test_check_objectives():
    assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), {"start": PLAN}) == 7
    assert CHECKERS[NAME](_data(), Spec("min_total_completion", ()), {"start": PLAN}) == 12
    assert CHECKERS[NAME](_data(due=[4, 4]), Spec("min_total_tardiness", ()), {"start": PLAN}) == 4


def test_check_rejects_broken_schedules():
    overlap, out_of_order, fractional = [[0, 2], [1, 5]], [[0, 1], [2, 5]], [[0.0, 2], [2, 5]]
    for bad in (overlap, out_of_order, fractional, [[0, 2]], [[-1, 2], [2, 5]]):
        assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), {"start": bad}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "broken", "satisfying"),
    [
        ("permutation", {}, [[0, 5], [2, 3]], PLAN),
        ("release", {"release": [1, 0]}, PLAN, [[1, 3], [3, 6]]),
        ("deadline", {"deadline": [6, 6]}, PLAN, JOB_1_FIRST),
        ("no_wait", {}, PLAN, [[0, 2], [4, 5]]),
        ("precedence", {"precedence": [[1, 0]]}, PLAN, JOB_1_FIRST),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, broken, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_makespan", (constraint,)), {"start": broken}) is None
    assert CHECKERS[NAME](data, Spec("min_makespan", (constraint,)), {"start": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_makespan", ()), {"start": broken}) is not None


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
