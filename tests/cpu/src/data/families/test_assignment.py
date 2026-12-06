import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Spec
from src.data.paradigms.brute_force import SOLVERS as BRUTE_FORCE_SOLVERS
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

NAME = "assignment"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
COST = [[1, 5, 2], [4, 1, 3]]


def _data(**extra):
    return {"n_agents": 2, "n_tasks": 3, "cost": COST, **extra}


def _specs(rng: np.random.Generator, count: int) -> list[Spec]:
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    for _ in range(count):
        size = int(rng.integers(2, 6))
        picked = rng.choice(len(INFO.constraints), size=size, replace=False)
        objective = INFO.objectives[int(rng.integers(0, len(INFO.objectives)))]
        specs.append(Spec(objective, tuple(INFO.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    assign = {"assign": [0, 1, 0]}
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), assign) == 4
    assert CHECKERS[NAME]({**_data(), "profit": COST}, Spec("max_profit", ()), assign) == 4
    assert CHECKERS[NAME]({**_data(), "load": COST}, Spec("min_max_load", ()), assign) == 3
    assert CHECKERS[NAME]({**_data(), "fixed_cost": [10, 20]}, Spec("min_cost_fixed", ()), assign) == 34
    assert CHECKERS[NAME]({**_data(), "fixed_cost": [10, 20]}, Spec("min_cost_fixed", ()), {"assign": [0, 0, 0]}) == 18


def test_check_rejects_malformed():
    for bad in ({"assign": [0, 1]}, {"assign": [0, 2, 0]}, {"assign": [0, True, 0]}, {"x": [0, 1, 0]}, [0, 1, 0]):
        assert CHECKERS[NAME](_data(), Spec("min_cost", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("capacity", {"load": [[3, 3, 3], [1, 1, 1]], "capacity": [3, 3]}, [0, 0, 1], [0, 1, 1]),
        ("max_tasks", {"max_tasks": [1, 3]}, [0, 0, 1], [0, 1, 1]),
        ("min_tasks", {"min_tasks": [2, 0]}, [0, 1, 1], [0, 0, 1]),
        ("conflicts", {"conflicts": [[0, 2]]}, [0, 1, 0], [0, 1, 1]),
        ("together", {"together": [[1, 2]]}, [0, 1, 0], [0, 1, 1]),
        ("forbidden", {"forbidden": [[1, 2]]}, [0, 1, 1], [0, 1, 0]),
        ("implies", {"shared": {"implies": [[0, 1]]}}, [0, 1, 1], [0, 0, 1]),
        ("excludes", {"shared": {"excludes": [[0, 1]]}}, [0, 0, 1], [0, 1, 1]),
        ("either_or", {"shared": {"either_or": [[3, 4]]}}, [0, 0, 0], [1, 0, 0]),
        ("at_most_k", {"shared": {"at_most_k": {"group": [0, 1, 2], "k": 1}}}, [0, 0, 1], [0, 1, 1]),
        ("at_least_k", {"shared": {"at_least_k": {"group": [0, 1, 2], "k": 2}}}, [0, 1, 1], [0, 0, 1]),
        ("budget", {"shared": {"budget": {"weight": [5, 5, 5, 1, 1, 1], "limit": 7}}}, [0, 0, 1], [0, 1, 1]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"assign": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"assign": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_cost", ()), {"assign": violating}) is not None


def test_every_constraint_belongs_to_the_family():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 12


def test_reference_models_match_brute_force(subtests):
    rng = np.random.default_rng(0)
    specs = _specs(rng, 40)
    assert specs
    for spec in specs:
        for feasible in (True, False) if NUMBERS.supports_infeasible(spec) else (True,):
            with subtests.test(spec=spec, feasible=feasible):
                for _ in range(2):
                    data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=True), feasible)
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
            spec = Spec(objective, ("capacity", "conflicts", "budget"))
            data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=False), feasible=True)
            milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
