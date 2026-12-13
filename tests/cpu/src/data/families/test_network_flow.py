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

NAME = "network_flow"
INFO = FAMILIES[NAME]
NUMBERS = NUMBER_MODULES[NAME]
CAPACITY = [[0, 5, 3], [0, 0, 4], [0, 0, 0]]
FLOW = [[0, 4, 3], [0, 0, 4], [0, 0, 0]]


def _max_flow(**extra):
    return {"n_nodes": 3, "capacity": CAPACITY, "source": 0, "sink": 2, **extra}


def _min_cost(**extra):
    cost = [[0, 1, 5], [0, 0, 1], [0, 0, 0]]
    return {"n_nodes": 3, "capacity": CAPACITY, "cost": cost, "supply": [7, 0, -7], **extra}


def test_check_objectives():
    assert CHECKERS[NAME](_max_flow(), Spec("max_flow", ()), {"flow": FLOW}) == 7
    assert CHECKERS[NAME](_min_cost(), Spec("min_cost_flow", ()), {"flow": FLOW}) == 4 + 15 + 4


def test_check_rejects_broken_flows():
    unbalanced = [[0, 4, 3], [0, 0, 3], [0, 0, 0]]
    over = [[0, 6, 1], [0, 0, 6], [0, 0, 0]]
    for bad in ({"flow": unbalanced}, {"flow": over}, {"flow": [[0, 4.0, 3], [0, 0, 4], [0, 0, 0]]}, {"flow": [[0]]}):
        assert CHECKERS[NAME](_max_flow(), Spec("max_flow", ()), bad) is None
        assert CHECKERS[NAME](_min_cost(), Spec("min_cost_flow", ()), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "satisfying"),
    [
        ("node_capacity", {"node_capacity": [0, 4, 6]}, [[0, 3, 3], [0, 0, 3], [0, 0, 0]]),
        ("min_shipment", {"min_shipment": 4}, [[0, 4, 0], [0, 0, 4], [0, 0, 0]]),
        ("max_arcs", {"max_arcs": 1}, [[0, 0, 3], [0, 0, 0], [0, 0, 0]]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, satisfying):
    data = _max_flow(**extra)
    assert CHECKERS[NAME](data, Spec("max_flow", (constraint,)), {"flow": FLOW}) is None
    assert CHECKERS[NAME](data, Spec("max_flow", (constraint,)), {"flow": satisfying}) is not None
    assert CHECKERS[NAME](data, Spec("max_flow", ()), {"flow": FLOW}) is not None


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
