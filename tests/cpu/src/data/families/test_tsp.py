import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Spec
from src.data.paradigms.brute_force import CAN_SOLVE as CAN_BRUTE_FORCE
from src.data.paradigms.brute_force import SOLVERS as BRUTE_FORCE_SOLVERS
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

NAME = "tsp"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]


def _data(**extra):
    return {"n_cities": 4, "cost": [[0, 1, 9, 4], [3, 0, 2, 9], [9, 6, 0, 5], [7, 9, 8, 0]], **extra}


def _specs(rng: np.random.Generator, count: int) -> list[Spec]:
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    for _ in range(count):
        size = int(rng.integers(1, len(INFO.constraints) + 1))
        picked = rng.choice(len(INFO.constraints), size=size, replace=False)
        objective = INFO.objectives[int(rng.integers(0, len(INFO.objectives)))]
        specs.append(Spec(objective, tuple(INFO.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    tour = {"tour": [0, 1, 2, 3]}
    assert CHECKERS[NAME](_data(), Spec("min_cost", ()), tour) == 1 + 2 + 5 + 7
    assert CHECKERS[NAME](_data(), Spec("min_max_leg", ()), tour) == 7


def test_check_rejects_malformed_tours():
    for bad in (
        {"tour": [0, 1, 2]},
        {"tour": [1, 0, 2, 3]},
        {"tour": [0, 1, 1, 3]},
        {"tour": [0, True, 2, 3]},
        {"tour": [0, "1", 2, 3]},
        {"x": [0, 1, 2, 3]},
        [0, 1, 2, 3],
    ):
        assert CHECKERS[NAME](_data(), Spec("min_cost", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("forbidden", {"forbidden": [[1, 2]]}, [0, 1, 2, 3], [0, 1, 3, 2]),
        ("precedence", {"precedence": [[3, 1]]}, [0, 1, 2, 3], [0, 3, 1, 2]),
        ("must_follow", {"must_follow": [[3, 1]]}, [0, 1, 2, 3], [0, 2, 3, 1]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"tour": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_cost", (constraint,)), {"tour": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_cost", ()), {"tour": violating}) is not None


def test_every_constraint_and_field_is_described():
    rng = np.random.default_rng(0)
    for objective in INFO.objectives:
        data = NUMBERS.sample(rng, Spec(objective, INFO.constraints), NUMBERS.sample_size(rng, tiny=True), True)
        assert set(data) == set(INFO.field_text)


def test_reference_models_match_brute_force(subtests):
    rng = np.random.default_rng(0)
    for spec in _specs(rng, 20):
        for feasible in (True, False) if NUMBERS.supports_infeasible(spec) else (True,):
            with subtests.test(spec=spec, feasible=feasible):
                for _ in range(3):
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
            spec = Spec(objective, ("forbidden", "precedence"))
            data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=False), feasible=True)
            milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective


def test_generated_problems_bind(subtests):
    for seed in range(3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), INFO, tiny=True)
            assert problem.family == INFO.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
