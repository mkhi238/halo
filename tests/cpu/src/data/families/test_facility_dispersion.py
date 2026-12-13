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

NAME = "facility_dispersion"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
PLAN = {"selected": [1, 2, 3]}


def _data(**extra):
    position = [0, 3, 10, 20]
    distance = [[abs(a - b) for b in position] for a in position]
    return {"n_sites": 4, "distance": distance, "p": 3, **extra}


def test_check_objectives():
    assert CHECKERS[NAME](_data(), Spec("max_sum", ()), PLAN) == 7 + 17 + 10
    assert CHECKERS[NAME](_data(), Spec("max_min", ()), PLAN) == 7


def test_check_rejects_broken_selections():
    for bad in ({"selected": [1, 2]}, {"selected": [1, 1, 2]}, {"selected": [1, 2, 4]}, {"selected": [1.0, 2, 3]}):
        assert CHECKERS[NAME](_data(), Spec("max_sum", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "satisfying"),
    [
        ("forbidden_pairs", {"forbidden_pairs": [[2, 3]]}, [0, 1, 3]),
        ("must_open", {"must_open": [0]}, [0, 1, 3]),
        ("site_budget", {"cost": [1, 10, 10, 10], "budget": 21}, [0, 1, 3]),
        ("min_distance", {"min_distance": 8}, [0, 2, 3]),
        ("region_cap", {"region": [0, 1, 2, 2], "region_cap": 1}, [0, 1, 3]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("max_sum", (constraint,)), PLAN) is None
    assert CHECKERS[NAME](data, Spec("max_sum", (constraint,)), {"selected": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("max_sum", ()), PLAN) is not None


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
