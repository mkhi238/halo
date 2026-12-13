import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Spec
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

NAME = "aircraft_landing"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
SCHEDULE = {"landing": [10, 12, 20]}


def _data(**extra):
    return {"n_planes": 3, "earliest": [5, 5, 15], "target": [10, 15, 18], "latest": [20, 20, 30], **extra}


def test_check_objectives():
    penalties = {"early_penalty": [1, 2, 3], "late_penalty": [4, 5, 6]}
    assert CHECKERS[NAME](_data(**penalties), Spec("min_penalty", ()), SCHEDULE) == 6 + 12
    assert CHECKERS[NAME](_data(), Spec("max_min_gap", ()), SCHEDULE) == 2
    assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), SCHEDULE) == 20


def test_check_rejects_broken_schedules():
    for bad in (
        {"landing": [4, 12, 20]},
        {"landing": [10, 12]},
        {"landing": [10.0, 12, 20]},
        {"landing": [10, 12, 31]},
    ):
        assert CHECKERS[NAME](_data(), Spec("min_makespan", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "satisfying"),
    [
        ("separation", {"separation": [[0, 3, 3], [3, 0, 3], [3, 3, 0]]}, [10, 13, 20]),
        ("fixed_order", {}, [10, 12, 20]),
        ("precedence", {"precedence": [[1, 0]]}, [11, 10, 20]),
        ("max_late", {"max_late": 0}, [10, 12, 18]),
        ("max_delay", {"max_delay": 1}, [10, 12, 19]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, satisfying):
    data = _data(**extra)
    broken = {"landing": [12, 10, 20]} if constraint == "fixed_order" else SCHEDULE
    assert CHECKERS[NAME](data, Spec("min_makespan", (constraint,)), broken) is None
    assert CHECKERS[NAME](data, Spec("min_makespan", (constraint,)), {"landing": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("min_makespan", ()), broken) is not None


def test_every_field_is_described():
    rng = np.random.default_rng(0)
    for objective in INFO.objectives:
        data = NUMBERS.sample(rng, Spec(objective, INFO.constraints), NUMBERS.sample_size(rng, tiny=True), True)
        assert set(data) <= set(INFO.field_text)


def test_reference_models_agree_and_their_solutions_check(subtests):
    rng = np.random.default_rng(0)
    specs = [Spec(o, (c,)) for o in INFO.objectives for c in INFO.constraints]
    specs += [Spec(o, INFO.constraints) for o in INFO.objectives]
    for spec in specs:
        for feasible in (True, False) if NUMBERS.supports_infeasible(spec) else (True,):
            with subtests.test(spec=spec, feasible=feasible):
                for tiny in (True, False):
                    data = NUMBERS.sample(rng, spec, NUMBERS.sample_size(rng, tiny=tiny), feasible)
                    milp, cp = MILP_SOLVERS[NAME](data, spec), CP_SOLVERS[NAME](data, spec)
                    assert milp.status == cp.status == (OPTIMAL if feasible else INFEASIBLE)
                    assert milp.objective == cp.objective
                    for solved in (milp, cp):
                        if solved.status == OPTIMAL:
                            assert CHECKERS[NAME](data, spec, solved.solution) == solved.objective


def test_generated_problems_bind(subtests):
    for seed in range(3):
        with subtests.test(seed=seed):
            problem = generate_problem(np.random.default_rng(seed), INFO, tiny=True)
            assert problem.family == INFO.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
