import itertools

import numpy as np
import pytest

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import INFEASIBLE, OPTIMAL

FAMILY = AssignmentFamily()
ALL = FAMILY.constraints
SUBSETS = [c for r in range(len(ALL) + 1) for c in itertools.combinations(ALL, r)]


def _base(n_agents=2, n_tasks=3, **extra):
    return {"n_agents": n_agents, "n_tasks": n_tasks, "cost": [[1, 5, 2], [4, 1, 3]], **extra}


def test_check_base_objective_and_malformed():
    data = _base()
    assert FAMILY.check(data, (), {"assign": [0, 1, 0]}) == 1 + 1 + 2
    for bad in ({"assign": [0, 1]}, {"assign": [0, 2, 0]}, {"assign": [0, True, 0]}, {"x": [0, 1, 0]}, [0, 1, 0]):
        assert FAMILY.check(data, (), bad) is None


@pytest.mark.parametrize(
    ("constraint", "extra", "violating", "satisfying"),
    [
        ("capacity", {"load": [[3, 3, 3], [1, 1, 1]], "capacity": [3, 3]}, [0, 0, 1], [0, 1, 1]),
        ("max_tasks", {"max_tasks": [1, 3]}, [0, 0, 1], [0, 1, 1]),
        ("conflicts", {"conflicts": [[0, 2]]}, [0, 1, 0], [0, 1, 1]),
        ("together", {"together": [[1, 2]]}, [0, 1, 0], [0, 1, 1]),
        ("forbidden", {"forbidden": [[1, 2]]}, [0, 1, 1], [0, 1, 0]),
    ],
)
def test_check_enforces_each_constraint(constraint, extra, violating, satisfying):
    data = _base(**extra)
    assert FAMILY.check(data, (constraint,), {"assign": violating}) is None
    assert FAMILY.check(data, (constraint,), {"assign": satisfying}) is not None
    assert FAMILY.check(data, (), {"assign": violating}) is not None


def test_reference_models_match_brute_force_on_every_constraint_subset(subtests):
    rng = np.random.default_rng(0)
    assert SUBSETS
    for constraints in SUBSETS:
        for feasible in (True, False) if FAMILY.supports_infeasible(constraints) else (True,):
            with subtests.test(constraints=constraints, feasible=feasible):
                for _ in range(3):
                    data = FAMILY.sample(rng, constraints, FAMILY.sample_size(rng, tiny=True), feasible)
                    brute = FAMILY.solve_brute_force(data, constraints)
                    assert brute.status == (OPTIMAL if feasible else INFEASIBLE)
                    for solved in (FAMILY.solve_milp(data, constraints), FAMILY.solve_cp(data, constraints)):
                        assert (solved.status, solved.objective) == (brute.status, brute.objective)
                        if solved.status == OPTIMAL:
                            assert FAMILY.check(data, constraints, solved.solution) == solved.objective


def test_normal_sizes_solve_and_agree():
    rng = np.random.default_rng(1)
    data = FAMILY.sample(rng, ALL, FAMILY.sample_size(rng, tiny=False), feasible=True)
    milp, cp = FAMILY.solve_milp(data, ALL), FAMILY.solve_cp(data, ALL)
    assert milp.status == OPTIMAL
    assert milp.objective == cp.objective


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
