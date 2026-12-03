import numpy as np
import pytest

from src.data.families.base import INFEASIBLE, OPTIMAL, Spec
from src.data.families.production_planning import ProductionPlanningFamily
from src.data.families.shared import SHARED_CONSTRAINTS
from src.data.generator import generate_problem

FAMILY = ProductionPlanningFamily()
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
    specs = [Spec(o, (c,)) for o in FAMILY.objectives for c in FAMILY.constraints]
    for _ in range(count):
        size = int(rng.integers(2, 6))
        picked = rng.choice(len(FAMILY.constraints), size=size, replace=False)
        objective = FAMILY.objectives[int(rng.integers(0, len(FAMILY.objectives)))]
        specs.append(Spec(objective, tuple(FAMILY.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    batched = {"produce": BATCHED}
    assert FAMILY.check(_data(), Spec("min_cost", ()), batched) == 22
    assert FAMILY.check(_data(), Spec("min_cost", ()), {"produce": JUST_IN_TIME}) == 30
    assert FAMILY.check(_data(), Spec("max_profit", ()), {**batched, "sell": [[1, 2], [0, 1]]}) == 4
    assert FAMILY.check(_data(), Spec("max_profit", ()), {**batched, "sell": [[1, 1], [0, 0]]}) == -12
    assert FAMILY.check(_data(), Spec("min_peak_inventory", ()), batched) == 2
    assert FAMILY.check(_data(), Spec("min_setups", ()), batched) == 2
    assert FAMILY.check(_data(), Spec("min_setups", ()), {"produce": JUST_IN_TIME}) == 3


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
        assert FAMILY.check(_data(), Spec("min_cost", ()), bad) is None
    for sell in (None, [[1, 3], [0, 1]], [[1, 2]]):
        assert FAMILY.check(_data(), Spec("max_profit", ()), {"produce": BATCHED, "sell": sell}) is None


def test_initial_inventory_covers_early_demand():
    late = {"produce": [[0, 2], [0, 1]]}
    assert FAMILY.check(_data(initial_inventory=[1, 0]), Spec("min_cost", ()), late) is None
    assert FAMILY.check(_data(initial_inventory=[1, 0]), Spec("min_cost", ("initial_inventory",)), late) == 19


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
    assert FAMILY.check(data, Spec("min_cost", (constraint,)), {"produce": violating}) is None
    assert FAMILY.check(data, Spec("min_cost", (constraint,)), {"produce": satisfying}) is not None
    assert FAMILY.check(data, Spec("min_cost", ()), {"produce": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(FAMILY.constraints)) == len(FAMILY.constraints) == 12
    rng = np.random.default_rng(0)
    for objective in FAMILY.objectives:
        data = FAMILY.sample(rng, Spec(objective, FAMILY.constraints), FAMILY.sample_size(rng, tiny=True), True)
        assert set(data) - {"shared"} <= set(FAMILY.field_text)
        assert set(data["shared"]) == set(SHARED_CONSTRAINTS)


def test_reference_models_match_brute_force(subtests):
    rng = np.random.default_rng(0)
    for spec in _specs(rng, 30):
        for feasible in (True, False) if FAMILY.supports_infeasible(spec) else (True,):
            with subtests.test(spec=spec, feasible=feasible):
                for _ in range(2):
                    data = FAMILY.sample(rng, spec, FAMILY.sample_size(rng, tiny=True), feasible)
                    assert FAMILY.can_brute_force(data)
                    brute = FAMILY.solve_brute_force(data, spec)
                    assert brute.status == (OPTIMAL if feasible else INFEASIBLE)
                    for solved in (FAMILY.solve_milp(data, spec), FAMILY.solve_cp(data, spec)):
                        assert (solved.status, solved.objective) == (brute.status, brute.objective)
                        if solved.status == OPTIMAL:
                            assert FAMILY.check(data, spec, solved.solution) == solved.objective


def test_normal_sizes_solve_and_agree(subtests):
    rng = np.random.default_rng(1)
    for objective in FAMILY.objectives:
        with subtests.test(objective=objective):
            spec = Spec(objective, ("min_lot", "max_inventory", "budget"))
            data = FAMILY.sample(rng, spec, FAMILY.sample_size(rng, tiny=False), feasible=True)
            milp, cp = FAMILY.solve_milp(data, spec), FAMILY.solve_cp(data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective


def test_generated_problems_bind(subtests):
    for seed in (0, 1, 3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), FAMILY, tiny=True)
            assert problem.family == FAMILY.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
