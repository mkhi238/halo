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

NAME = "transportation"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
DIRECT = [[2, 0], [0, 2]]
SPREAD = [[1, 1], [1, 1]]
LEANING = [[2, 1], [0, 1]]
CROSSED = [[0, 2], [2, 0]]


def _data(**extra):
    return {
        "n_suppliers": 2,
        "n_customers": 2,
        "supply": [3, 2],
        "demand": [2, 2],
        "cost": [[1, 4], [3, 2]],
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
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), {"ship": DIRECT}) == 6
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), {"ship": SPREAD}) == 10
    fixed = _data(fixed_cost=[[5, 5], [5, 5]])
    assert CHECKERS[NAME](fixed, Spec("min_cost_fixed_charge", ()), {"ship": DIRECT}) == 16
    assert CHECKERS[NAME](fixed, Spec("min_cost_fixed_charge", ()), {"ship": SPREAD}) == 30
    assert CHECKERS[NAME](_data(), Spec("min_bottleneck_cost", ()), {"ship": DIRECT}) == 2
    assert CHECKERS[NAME](_data(), Spec("min_bottleneck_cost", ()), {"ship": SPREAD}) == 4
    priced = _data(price=[5, 6])
    assert CHECKERS[NAME](priced, Spec("max_profit", ()), {"ship": DIRECT}) == 16
    assert CHECKERS[NAME](priced, Spec("max_profit", ()), {"ship": [[1, 0], [0, 0]]}) == 4
    assert CHECKERS[NAME](priced, Spec("max_profit", ()), {"ship": [[0, 0], [0, 0]]}) == 0
    assert CHECKERS[NAME](priced, Spec("max_profit", ()), {"ship": [[3, 0], [0, 0]]}) is None


def test_check_rejects_malformed_and_unbalanced():
    for bad in (
        {"ship": [[2, 0]]},
        {"ship": [[2, 0], [0]]},
        {"ship": [[2, 0], [0, -1]]},
        {"ship": [[2, 0], [0, 2.0]]},
        {"ship": [[True, 1], [1, 1]]},
        {"x": DIRECT},
        [DIRECT],
    ):
        assert CHECKERS[NAME](_data(), Spec("min_cost", ()), bad) is None
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), {"ship": [[1, 0], [0, 2]]}) is None
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), {"ship": [[2, 1], [0, 2]]}) is None
    assert CHECKERS[NAME](_data(supply=[1, 3]), Spec("min_cost", ()), {"ship": DIRECT}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("route_capacity", {"route_capacity": [[1, 2], [2, 2]]}, DIRECT, SPREAD),
        ("min_shipment", {"min_shipment": 2}, SPREAD, DIRECT),
        ("max_sources", {"max_sources": [1, 1]}, SPREAD, DIRECT),
        ("forbidden", {"forbidden": [[0, 1]]}, SPREAD, DIRECT),
        ("min_usage", {"min_usage": [3, 0]}, DIRECT, LEANING),
        ("implies", {"shared": {"implies": [[0, 1]]}}, DIRECT, SPREAD),
        ("excludes", {"shared": {"excludes": [[0, 3]]}}, DIRECT, CROSSED),
        ("either_or", {"shared": {"either_or": [[1, 2]]}}, DIRECT, SPREAD),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 1, 2, 3], "k": 2}}}, SPREAD, DIRECT),
        ("at_least_k", {"shared": {"at_least_k": {"group": [0, 1, 2, 3], "k": 3}}}, DIRECT, SPREAD),
        ("budget", {"shared": {"budget": {"weight": [5, 5, 1, 1], "limit": 6}}}, SPREAD, CROSSED),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"ship": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"ship": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_cost", ()), {"ship": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 11
    assert "i // n_customers" in INFO.choice_text and "i % n_customers" in INFO.choice_text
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
            spec = Spec(objective, ("route_capacity", "min_usage", "budget"))
            data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=False), feasible=True)
            milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective


def test_generated_problems_bind(subtests):
    for seed in (0, 2, 3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), INFO, tiny=True)
            assert problem.family == INFO.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
