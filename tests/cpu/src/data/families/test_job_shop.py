import time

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

NAME = "job_shop"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
# Job 0 runs on machine 0 then 1, job 1 on machine 1 then 0; SCHEDULE is valid, no-wait and has makespan 5.
SCHEDULE = [[0, 2], [0, 2]]
DELAYED = [[0, 3], [1, 3]]
FOLLOWING = [[3, 5], [0, 2]]


def _data(**extra):
    return {"n_jobs": 2, "n_machines": 2, "operations": [[[0, 2], [1, 3]], [[1, 2], [0, 1]]], "horizon": 10, **extra}


def _specs(rng: np.random.Generator, count: int) -> list[Spec]:
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    for _ in range(count):
        size = int(rng.integers(2, 6))
        picked = rng.choice(len(INFO.constraints), size=size, replace=False)
        objective = INFO.objectives[int(rng.integers(0, len(INFO.objectives)))]
        specs.append(Spec(objective, tuple(INFO.constraints[i] for i in sorted(picked))))
    return specs


def test_check_objectives():
    solution = {"start": SCHEDULE}
    assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), solution) == 5
    assert CHECKERS[NAME](_data(weight=[2, 3]), Spec("min_weighted_completion", ()), solution) == 19
    assert CHECKERS[NAME](_data(due=[4, 4]), Spec("min_total_tardiness", ()), solution) == 1
    assert CHECKERS[NAME](_data(due=[4, 4]), Spec("min_max_lateness", ()), solution) == 1
    assert CHECKERS[NAME](_data(due=[6, 5]), Spec("min_total_tardiness", ()), solution) == 0
    assert CHECKERS[NAME](_data(due=[6, 5]), Spec("min_max_lateness", ()), solution) == -1
    assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), {"start": DELAYED}) == 6


def test_check_rejects_malformed_and_invalid():
    for bad in (
        {"start": [[0, 2]]},
        {"start": [[0, 2], [0]]},
        {"start": [[0, 2], [0, True]]},
        {"start": [[0, 2], [-1, 2]]},
        {"start": [[0, 2.0], [0, 2]]},
        {"x": SCHEDULE},
        [1],
        {"start": [[0, 1], [0, 2]]},
        {"start": [[0, 2], [1, 3]]},
        {"start": [[0, 8], [0, 2]]},
    ):
        assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("release", {"release": [0, 1]}, SCHEDULE, DELAYED),
        ("deadline", {"deadline": [5, 3]}, DELAYED, SCHEDULE),
        ("unavailable", {"unavailable": [[[2, 3]], []]}, SCHEDULE, DELAYED),
        ("precedence", {"precedence": [[1, 0]]}, SCHEDULE, FOLLOWING),
        ("no_wait", {}, DELAYED, SCHEDULE),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _data(**extra)
    assert CHECKERS[NAME](data, Spec("min_makespan", (constraint,)), {"start": violating}) is None
    assert CHECKERS[NAME](data, Spec("min_makespan", (constraint,)), {"start": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_makespan", ()), {"start": violating}) is not None


def test_every_constraint_and_field_is_described():
    assert len(set(INFO.constraints)) == len(INFO.constraints) == 5
    assert set(INFO.constraint_text) == set(INFO.constraints)
    assert set(INFO.objective_text) == set(INFO.objectives)
    rng = np.random.default_rng(0)
    for objective in INFO.objectives:
        data = NUMBERS.sample(rng, Spec(objective, INFO.constraints), NUMBERS.sample_size(rng, tiny=True), True)
        assert "shared" not in data
        assert set(data) <= set(INFO.field_text)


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
            spec = Spec(objective, ("release", "unavailable", "precedence"))
            data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=False), feasible=True)
            began = time.perf_counter()
            milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
            assert milp.status == OPTIMAL
            assert milp.objective == cp.objective
            assert time.perf_counter() - began < 10


def test_generated_problems_bind(subtests):
    for seed in (0, 2, 3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), INFO, tiny=True)
            assert problem.family == INFO.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
