import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Spec
from src.data.paradigms.brute_force import CAN_SOLVE as CAN_BRUTE_FORCE
from src.data.paradigms.brute_force import SOLVERS as BRUTE_FORCE_SOLVERS
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

NAME = "production_planning"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
BATCHED = [[3, 0], [0, 1]]
JUST_IN_TIME = [[1, 2], [0, 1]]


def _data(**extra):
    return {
        "n_products": 2,
        "n_periods": 2,
        "demand": [[1, 2], [0, 1]],
        "capacity": [3, 3],
        "unit_cost": [1, 2],
        "setup_cost": [10, 5],
        "holding_cost": [1, 1],
        "price": [6, 8],
        **extra,
    }


def _specs(rng: np.random.Generator, count: int) -> list[Spec]:
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    for _ in range(count):
        size = int(rng.integers(2, 6))
        picked = rng.choice(len(INFO.constraints), size=size, replace=False)
        objective = INFO.objectives[int(rng.integers(0, len(INFO.objectives)))]
        specs.append(Spec(objective, tuple(INFO.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    batched = {"produce": BATCHED}
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), batched) == 22
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), {"produce": JUST_IN_TIME}) == 30
    assert CHECKERS[NAME](_data(), Spec("max_profit", ()), {**batched, "sell": [[1, 2], [0, 1]]}) == 4
    assert CHECKERS[NAME](_data(), Spec("max_profit", ()), {**batched, "sell": [[1, 1], [0, 0]]}) == -12
    assert CHECKERS[NAME](_data(), Spec("min_peak_inventory", ()), batched) == 2
    assert CHECKERS[NAME](_data(), Spec("min_setups", ()), batched) == 2
    assert CHECKERS[NAME](_data(), Spec("min_setups", ()), {"produce": JUST_IN_TIME}) == 3


def test_check_rejects_malformed_unmet_demand_and_over_capacity():
    for bad in (
        {"produce": [[3, 0]]},
        {"produce": [[3, -1], [0, 1]]},
        {"produce": [[3, True], [0, 1]]},
        {"make": BATCHED},
        BATCHED,
        {"produce": [[0, 3], [0, 1]]},
        {"produce": [[3, 0], [1, 1]]},
    ):
        assert CHECKERS[NAME](_data(), Spec("min_cost", ()), bad) is None
    for sell in (None, [[1, 3], [0, 1]], [[1, 2]]):
        assert CHECKERS[NAME](_data(), Spec("max_profit", ()), {"produce": BATCHED, "sell": sell}) is None


def test_initial_inventory_covers_early_demand():
    late = {"produce": [[0, 2], [0, 1]]}
    assert CHECKERS[NAME](_data(initial_inventory=[1, 0]), Spec("min_cost", ()), late) is None
    assert CHECKERS[NAME](_data(initial_inventory=[1, 0]), Spec("min_cost", ("initial_inventory",)), late) == 19


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("max_inventory", {"max_inventory": [1, 0]}, BATCHED, JUST_IN_TIME),
        ("min_lot", {"min_lot": [2, 1]}, JUST_IN_TIME, BATCHED),
        ("exclusive", {"exclusive": [[0, 1]]}, JUST_IN_TIME, BATCHED),
        ("max_setups", {"max_setups": 1}, JUST_IN_TIME, BATCHED),
        ("end_stock", {"end_stock": [1, 0]}, BATCHED, [[3, 1], [0, 1]]),
        ("implies", {"shared": {"implies": [[0, 1]]}}, BATCHED, JUST_IN_TIME),
        ("excludes", {"shared": {"excludes": [[1, 3]]}}, JUST_IN_TIME, BATCHED),
        ("either_or", {"shared": {"either_or": [[1, 2]]}}, BATCHED, JUST_IN_TIME),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 1, 3], "k": 2}}}, JUST_IN_TIME, BATCHED),
        ("at_least_k", {"shared": {"at_least_k": {"group": [0, 1, 3], "k": 3}}}, BATCHED, JUST_IN_TIME),
        ("budget", {"shared": {"budget": {"weight": [5, 5, 1, 1], "limit": 7}}}, JUST_IN_TIME, BATCHED),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"produce": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"produce": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_cost", ()), {"produce": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 12
    rng = np.random.default_rng(0)
    for objective in INFO.objectives:
        data = NUMBERS.sample(rng, Spec(objective, INFO.constraints), NUMBERS.sample_size(rng, tiny=True), True)
        assert set(data) - {"shared"} <= set(INFO.field_text)
        assert set(data["shared"]) == set(SHARED_CONSTRAINTS)


def test_reference_models_match_brute_force(subtests):
    rng = np.random.default_rng(0)
    for spec in _specs(rng, 30):
        for feasible in (True, False) if NUMBERS.supports_infeasible(spec) else (True,):
            with subtests.test(spec=spec, feasible=feasible):
                for _ in range(2):
                    data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=True), feasible)
                    assert CAN_BRUTE_FORCE[NAME](data)
                    brute = BRUTE_FORCE_SOLVERS[NAME](data, spec)
                    assert brute.status == (OPTIMAL if feasible else INFEASIBLE)
                    for solved in (MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)):
                        assert (solved.status, solved.objective) == (brute.status, brute.objective)
                        if solved.status == OPTIMAL:
                            assert CHECKERS[NAME](data, spec, solved.solution) == solved.objective


def test_normal_sizes_solve_and_agree(subtests):
    rng = np.random.default_rng(1)
    for objective in INFO.objectives:
        with subtests.test(objective=objective):
            spec = Spec(objective, ("min_lot", "max_inventory", "budget"))
            data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=False), feasible=True)
            milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective


def test_generated_problems_bind(subtests):
    for seed in (0, 1, 3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), INFO, tiny=True)
            assert problem.family == INFO.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
