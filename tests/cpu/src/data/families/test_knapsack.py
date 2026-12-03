import numpy as np
import pytest

from src.data.families.base import INFEASIBLE, OPTIMAL, Spec
from src.data.families.knapsack import KnapsackFamily
from src.data.families.shared import SHARED_CONSTRAINTS
from src.data.generator import generate_problem

FAMILY = KnapsackFamily()


def _data(**extra):
    return {
        "n_items": 3,
        "n_dims": 2,
        "value": [5, 4, 3],
        "weight": [[2, 3, 4], [1, 2, 7]],
        "capacity": [9, 9],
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
    take = {"take": [1, 0, 1]}
    assert FAMILY.check(_data(), Spec("max_value", ()), take) == 8
    assert FAMILY.check(_data(target_value=8), Spec("min_weight", ()), take) == 6
    assert FAMILY.check(_data(), Spec("max_items", ()), take) == 2
    assert FAMILY.check(_data(target_value=8), Spec("min_max_usage", ()), take) == 8
    assert FAMILY.check(_data(target_value=9), Spec("min_weight", ()), take) is None


def test_check_rejects_malformed_and_over_capacity():
    for bad in ({"take": [1, 0]}, {"take": [1, 2, 0]}, {"take": [1, True, 0]}, {"x": [1, 0, 1]}, [1, 0, 1]):
        assert FAMILY.check(_data(), Spec("max_value", ()), bad) is None
    assert FAMILY.check(_data(), Spec("max_value", ()), {"take": [1, 1, 1]}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("one_per_class", {"item_class": [0, 1, 0]}, [1, 0, 1], [1, 1, 0]),
        ("mandatory", {"mandatory": [1]}, [1, 0, 1], [1, 1, 0]),
        ("min_items", {"min_items": 2}, [1, 0, 0], [1, 1, 0]),
        ("max_items", {"max_items": 1}, [1, 1, 0], [1, 0, 0]),
        ("min_value", {"min_value": 9}, [1, 0, 1], [1, 1, 0]),
        ("implies", {"shared": {"implies": [[0, 1]]}}, [1, 0, 1], [1, 1, 0]),
        ("excludes", {"shared": {"excludes": [[0, 1]]}}, [1, 1, 0], [1, 0, 1]),
        ("either_or", {"shared": {"either_or": [[1, 2]]}}, [1, 0, 0], [1, 1, 0]),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 1, 2], "k": 1}}}, [1, 1, 0], [1, 0, 0]),
        ("at_least_k", {"shared": {"at_least_k": {"group": [0, 1, 2], "k": 2}}}, [1, 0, 0], [1, 1, 0]),
        ("budget", {"shared": {"budget": {"weight": [5, 5, 1], "limit": 6}}}, [1, 1, 0], [1, 0, 1]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert FAMILY.check(data, Spec("max_value", (constraint,)), {"take": violating}) is None
    assert FAMILY.check(data, Spec("max_value", (constraint,)), {"take": satisfying}) is not None
    assert FAMILY.check(data, Spec("max_value", ()), {"take": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(FAMILY.constraints)) == len(FAMILY.constraints) == 11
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
            spec = Spec(objective, ("one_per_class", "min_items", "budget"))
            data = FAMILY.sample(rng, spec, FAMILY.sample_size(rng, tiny=False), feasible=True)
            milp, cp = FAMILY.solve_milp(data, spec), FAMILY.solve_cp(data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective


def test_generated_problems_bind(subtests):
    for seed in range(3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), FAMILY, tiny=True)
            assert problem.family == FAMILY.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
