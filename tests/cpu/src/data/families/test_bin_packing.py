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

NAME = "bin_packing"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]


def _data(**extra):
    return {"n_items": 4, "n_bins": 3, "size": [4, 3, 2, 5], "capacity": 7, "open_cost": [6, 2, 9], **extra}


def _specs(rng: np.random.Generator, count: int) -> list[Spec]:
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    for _ in range(count):
        size = int(rng.integers(2, 6))
        picked = rng.choice(len(INFO.constraints), size=size, replace=False)
        objective = INFO.objectives[int(rng.integers(0, len(INFO.objectives)))]
        specs.append(Spec(objective, tuple(INFO.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    packing = {"bin": [0, 0, 1, 1]}
    assert CHECKERS[NAME](_data(), Spec("min_bins", ()), packing) == 2
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), packing) == 8
    assert CHECKERS[NAME](_data(), Spec("min_max_load", ()), packing) == 7
    assert CHECKERS[NAME](_data(), Spec("min_max_load", ()), {"bin": [0, 1, 2, 2]}) == 7
    assert CHECKERS[NAME](_data(), Spec("min_max_load", ()), {"bin": [0, 1, 1, 2]}) == 5
    valued = _data(value=[5, 6, 7, 8])
    assert CHECKERS[NAME](valued, Spec("max_packed_value", ()), {"bin": [0, -1, -1, 1]}) == 13
    assert CHECKERS[NAME](valued, Spec("max_packed_value", ()), {"bin": [-1, -1, -1, -1]}) == 0
    assert CHECKERS[NAME](valued, Spec("max_packed_value", ()), {"bin": [0, 0, 0, -1]}) is None


def test_check_rejects_malformed_and_unpacked():
    for bad in (
        {"bin": [0, 0, 1]},
        {"bin": [0, 0, 1, 3]},
        {"bin": [0, 0, 1, True]},
        {"bin": [0, 0, 1, 1.0]},
        {"x": [0, 0, 1, 1]},
        [0],
    ):
        assert CHECKERS[NAME](_data(), Spec("min_bins", ()), bad) is None
    assert CHECKERS[NAME](_data(), Spec("min_bins", ()), {"bin": [0, 0, 1, -1]}) is None
    assert CHECKERS[NAME](_data(), Spec("min_bins", ()), {"bin": [0, 0, 0, 1]}) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("conflicts", {"conflicts": [[0, 1]]}, [0, 0, 1, 1], [0, 2, 1, 1]),
        ("together", {"together": [[1, 2]]}, [0, 0, 1, 1], [0, 1, 1, 2]),
        ("max_items_per_bin", {"max_items_per_bin": 2, "capacity": 9}, [0, 0, 0, 1], [0, 0, 1, 1]),
        ("bin_capacity", {"bin_capacity": [7, 4, 7]}, [0, 0, 1, 1], [0, 1, 2, 2]),
        ("forbidden", {"forbidden": [[3, 1], [0, 2]]}, [0, 0, 1, 1], [0, 0, 1, 2]),
        ("implies", {"shared": {"implies": [[0, 2]]}}, [0, 0, 1, 1], [0, 0, 2, 2]),
        ("excludes", {"shared": {"excludes": [[0, 1]]}}, [0, 0, 1, 1], [0, 0, 2, 2]),
        ("either_or", {"shared": {"either_or": [[1, 2]]}, "capacity": 14}, [0, 0, 0, 0], [0, 0, 1, 2]),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 1, 2], "k": 2}}}, [0, 1, 2, 2], [0, 0, 1, 1]),
        ("at_least_k", {"shared": {"at_least_k": {"group": [0, 1, 2], "k": 3}}}, [0, 0, 1, 1], [0, 1, 2, 2]),
        ("budget", {"shared": {"budget": {"weight": [5, 5, 1], "limit": 6}}}, [0, 0, 1, 1], [0, 0, 2, 2]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_bins", (constraint,)), {"bin": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_bins", (constraint,)), {"bin": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_bins", ()), {"bin": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 11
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
            spec = Spec(objective, ("conflicts", "bin_capacity", "budget"))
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
