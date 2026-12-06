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

NAME = "graph_coloring"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
COST = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 1, 1]]


def _data(**extra):
    return {"n_vertices": 4, "n_colors": 3, "edges": [[0, 1], [1, 2], [2, 3]], "cost": COST, **extra}


def _specs(rng: np.random.Generator, count: int) -> list[Spec]:
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    for _ in range(count):
        size = int(rng.integers(2, 6))
        picked = rng.choice(len(INFO.constraints), size=size, replace=False)
        objective = INFO.objectives[int(rng.integers(0, len(INFO.objectives)))]
        specs.append(Spec(objective, tuple(INFO.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    path = {"color": [0, 1, 0, 1]}
    assert CHECKERS[NAME](_data(), Spec("min_colors", ()), path) == 2
    assert CHECKERS[NAME](_data(), Spec("min_colors", ()), {"color": [0, 1, 2, 0]}) == 3
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), path) == 14
    assert CHECKERS[NAME](_data(), Spec("min_max_class_size", ()), path) == 2
    assert CHECKERS[NAME](_data(), Spec("min_max_class_size", ()), {"color": [0, 1, 0, 0]}) is None
    weighted = _data(weight=[5, 6, 7, 8])
    assert CHECKERS[NAME](weighted, Spec("max_colored_weight", ()), {"color": [0, -1, 0, 1]}) == 20
    assert CHECKERS[NAME](weighted, Spec("max_colored_weight", ()), {"color": [-1, -1, -1, -1]}) == 0
    assert CHECKERS[NAME](weighted, Spec("max_colored_weight", ()), {"color": [0, 0, -1, -1]}) is None


def test_uncolored_vertices_relax_pair_rules():
    weighted = _data(weight=[5, 6, 7, 8], separation=[[0, 1, 2]], same_color=[[1, 3]])
    spec = Spec("max_colored_weight", ("separation", "same_color"))
    assert CHECKERS[NAME](weighted, spec, {"color": [0, -1, 2, -1]}) == 12
    assert CHECKERS[NAME](weighted, spec, {"color": [0, 1, 0, -1]}) is None
    assert CHECKERS[NAME](weighted, spec, {"color": [0, 2, 0, 2]}) == 26


def test_check_rejects_malformed():
    for bad in (
        {"color": [0, 1, 0]},
        {"color": [0, 1, 0, 3]},
        {"color": [0, True, 0, 1]},
        {"color": [0, 1, 0, -1]},
        {"x": [0, 1, 0, 1]},
        [0, 1, 0, 1],
    ):
        assert CHECKERS[NAME](_data(), Spec("min_cost", ()), bad) is None
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), {"color": [0, 0, 1, 2]}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("precolored", {"precolored": [[0, 2]]}, [0, 1, 0, 1], [2, 1, 0, 1]),
        ("forbidden", {"forbidden": [[1, 1]]}, [0, 1, 0, 1], [0, 2, 0, 1]),
        ("color_capacity", {"color_capacity": [2, 2, 0]}, [0, 1, 2, 0], [0, 1, 0, 1]),
        ("same_color", {"same_color": [[0, 3]]}, [0, 1, 0, 1], [0, 1, 2, 0]),
        ("separation", {"separation": [[0, 1, 2]]}, [0, 1, 0, 1], [0, 2, 0, 1]),
        ("implies", {"shared": {"implies": [[0, 9]]}}, [0, 1, 0, 1], [0, 2, 0, 1]),
        ("excludes", {"shared": {"excludes": [[0, 5]]}}, [0, 1, 0, 1], [0, 2, 0, 1]),
        ("either_or", {"shared": {"either_or": [[9, 10]]}}, [0, 1, 0, 1], [0, 2, 0, 1]),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 2, 5], "k": 2}}}, [0, 1, 0, 1], [0, 2, 0, 1]),
        ("at_least_k", {"shared": {"at_least_k": {"group": [9, 10, 11], "k": 1}}}, [0, 1, 0, 1], [0, 2, 0, 1]),
        (
            "budget",
            {"shared": {"budget": {"weight": [1, 1, 1, 1, 1, 10, 1, 1, 1, 1, 1, 1], "limit": 5}}},
            [0, 1, 0, 1],
            [0, 2, 0, 1],
        ),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"color": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"color": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_cost", ()), {"color": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 11
    assert set(INFO.objective_text) == set(INFO.objectives)
    assert set(INFO.constraint_text) | set(SHARED_CONSTRAINTS) == set(INFO.constraints)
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
            spec = Spec(objective, ("forbidden", "color_capacity", "separation", "budget"))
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
