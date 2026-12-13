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

NAME = "cutting_stock"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
PLAN = [{"stock": 1, "cuts": [2, 1]}]
SPLIT = [{"stock": 1, "cuts": [2, 0]}, {"stock": 0, "cuts": [0, 1]}]


def _data(**extra):
    return {"n_items": 2, "n_stocks": 2, "stock_length": [50, 100], "length": [30, 20], "demand": [2, 1], **extra}


def test_check_objectives():
    assert CHECKERS[NAME](_data(), Spec("min_rolls", ()), {"rolls": PLAN}) == 1
    assert CHECKERS[NAME](_data(stock_cost=[5, 8]), Spec("min_cost", ()), {"rolls": SPLIT}) == 13
    assert CHECKERS[NAME](_data(), Spec("min_waste", ()), {"rolls": SPLIT}) == 150 - 80


def test_check_rejects_broken_cuts():
    short, over_length, bad_stock = (
        [{"stock": 1, "cuts": [1, 1]}],
        [{"stock": 0, "cuts": [2, 1]}],
        [{"stock": 2, "cuts": [2, 1]}],
    )
    for bad in (short, over_length, bad_stock, [{"stock": 1, "cuts": [2.0, 1]}], [{"stock": 1, "cuts": [2]}]):
        assert CHECKERS[NAME](_data(), Spec("min_rolls", ()), {"rolls": bad}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "satisfying"),
    [
        ("piece_limit", {"piece_limit": 2}, SPLIT),
        ("stock_limit", {"stock_limit": [2, 0]}, [{"stock": 0, "cuts": [1, 1]}, {"stock": 0, "cuts": [1, 0]}]),
        ("incompatible", {"incompatible": [[0, 1]]}, SPLIT),
        ("max_types", {"max_types": 1}, SPLIT),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_rolls", (constraint,)), {"rolls": PLAN}) is None
    assert CHECKERS[NAME](data, Spec("min_rolls", (constraint,)), {"rolls": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_rolls", ()), {"rolls": PLAN}) is not None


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
