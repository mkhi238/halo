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

NAME = "facility_location"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
PAIR = {"open": [1, 1, 0], "assign": [0, 1, 1, 0]}
ALONE = {"open": [1, 0, 0], "assign": [0, 0, 0, 0]}
LATER = {"open": [0, 1, 1], "assign": [1, 1, 2, 2]}


def _data(**extra):
    return {
        "n_sites": 3,
        "n_customers": 4,
        "distance": [[1, 4, 6, 3], [5, 2, 2, 7], [8, 6, 1, 2]],
        "demand": [2, 3, 1, 4],
        "opening_cost": [10, 8, 12],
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
    assert CHECKERS[NAME](_data(), Spec("min_total_cost", ()), PAIR) == 40
    assert CHECKERS[NAME](_data(p=2), Spec("p_median", ()), PAIR) == 22
    assert CHECKERS[NAME](_data(p=2), Spec("p_center", ()), PAIR) == 3
    assert CHECKERS[NAME](_data(p=1), Spec("p_median", ()), PAIR) is None
    assert CHECKERS[NAME](_data(p=1), Spec("p_center", ()), ALONE) == 6
    covering = _data(coverage_radius=2, opening_budget=20)
    assert CHECKERS[NAME](covering, Spec("max_covered_demand", ()), PAIR) == 6
    assert CHECKERS[NAME](covering, Spec("max_covered_demand", ()), LATER) == 8
    assert (
        CHECKERS[NAME](covering, Spec("max_covered_demand", ()), {"open": [1, 1, 1], "assign": [0, 1, 2, 2]}) is None
    )


def test_check_rejects_malformed_and_closed_sites():
    for bad in (
        {"open": [1, 1], "assign": [0, 1, 1, 0]},
        {"open": [1, 1, 0], "assign": [0, 1, 1]},
        {"open": [1, 2, 0], "assign": [0, 1, 1, 0]},
        {"open": [1, True, 0], "assign": [0, 1, 1, 0]},
        {"open": [1, 1, 0], "assign": [0, 1, 1, 3]},
        {"open": [1, 1, 0], "assign": [0, 1, 1, False]},
        {"open": [1, 1, 0], "assign": [0, 1, 2, 0]},
        {"assign": [0, 1, 1, 0]},
        [1],
    ):
        assert CHECKERS[NAME](_data(), Spec("min_total_cost", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("capacity", {"capacity": [6, 4, 5]}, {"open": [1, 1, 0], "assign": [0, 0, 1, 0]}, PAIR),
        ("max_sites", {"max_sites": 2}, {"open": [1, 1, 1], "assign": [0, 1, 2, 2]}, PAIR),
        ("max_distance", {"max_distance": 3}, ALONE, PAIR),
        ("forbidden", {"forbidden": [[0, 3]]}, PAIR, {"open": [1, 1, 0], "assign": [0, 1, 1, 1]}),
        ("must_open", {"must_open": [2]}, PAIR, LATER),
        ("implies", {"shared": {"implies": [[0, 2]]}}, PAIR, LATER),
        ("excludes", {"shared": {"excludes": [[0, 1]]}}, PAIR, LATER),
        ("either_or", {"shared": {"either_or": [[1, 2]]}}, ALONE, PAIR),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 1, 2], "k": 1}}}, PAIR, ALONE),
        ("at_least_k", {"shared": {"at_least_k": {"group": [0, 1, 2], "k": 2}}}, ALONE, PAIR),
        (
            "budget",
            {"shared": {"budget": {"weight": [5, 5, 1], "limit": 6}}},
            PAIR,
            {"open": [1, 0, 1], "assign": [0, 0, 2, 2]},
        ),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_total_cost", (constraint,)), violating) is None
    assert CHECKERS[NAME](data, Spec("min_total_cost", (constraint,)), satisfying) is not None
    assert CHECKERS[NAME](data, Spec("min_total_cost", ()), violating) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 11
    assert set(INFO.constraint_text) | set(SHARED_CONSTRAINTS) == set(INFO.constraints)
    assert set(INFO.objective_text) == set(INFO.objectives)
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
            spec = Spec(objective, ("capacity", "max_distance", "budget"))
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
