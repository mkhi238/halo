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

NAME = "diet"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
PLAN = {"servings": [2, 1, 0]}


def _data(**extra):
    content = [[10, 2], [3, 8], [5, 5]]
    return {"n_foods": 3, "n_nutrients": 2, "content": content, "cost": [4, 3, 2], "requirement": [20, 10], **extra}


def test_check_objectives():
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), PLAN) == 11
    assert CHECKERS[NAME](_data(), Spec("min_servings", ()), PLAN) == 3
    assert CHECKERS[NAME](_data(budget=11), Spec("max_nutrient", ()), PLAN) == 23
    assert CHECKERS[NAME](_data(budget=10), Spec("max_nutrient", ()), PLAN) is None


def test_check_rejects_broken_plans():
    for bad in ({"servings": [1, 1, 0]}, {"servings": [2, 1]}, {"servings": [2.0, 1, 0]}, {"servings": [3, -1, 2]}):
        assert CHECKERS[NAME](_data(), Spec("min_cost", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "satisfying"),
    [
        ("max_servings", {"max_servings": [1, 3, 3]}, [1, 1, 2]),
        ("nutrient_cap", {"nutrient_cap": [22, 20]}, [1, 0, 2]),
        ("min_variety", {"min_variety": 3}, [1, 1, 2]),
        ("exclusive", {"exclusive": [[0, 1]]}, [0, 0, 4]),
        ("total_servings", {"serving_limit": 2, "requirement": [10, 10]}, [0, 0, 2]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), PLAN) is None
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"servings": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_cost", ()), PLAN) is not None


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
