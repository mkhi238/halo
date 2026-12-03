import numpy as np
import pytest

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import OPTIMAL, Instance
from src.data.generator import INSTANCES_PER_PROBLEM, generate_problem, is_binding
from src.data.ground_truth import solve_instance

FAMILY = AssignmentFamily()


def test_generated_problems_are_solved_and_binding(subtests):
    rng = np.random.default_rng(7)
    for index in range(8):
        with subtests.test(index=index):
            problem = generate_problem(rng, FAMILY, tiny=True)
            assert len(problem.instances) == INSTANCES_PER_PROBLEM
            assert any(i.result.status == OPTIMAL for i in problem.instances)
            for dropped in problem.constraints:
                kept = tuple(c for c in problem.constraints if c != dropped)
                relaxed = [solve_instance(FAMILY, i.data, kept) for i in problem.instances]
                assert any(
                    (r.status, r.objective) != (i.result.status, i.result.objective)
                    for r, i in zip(relaxed, problem.instances, strict=True)
                )


def test_generation_is_deterministic_for_a_seed():
    first = generate_problem(np.random.default_rng(3), FAMILY, tiny=True)
    second = generate_problem(np.random.default_rng(3), FAMILY, tiny=True)
    assert first == second


def test_a_constraint_that_never_bites_is_not_binding():
    rng = np.random.default_rng(0)
    data = FAMILY.sample(rng, (), FAMILY.sample_size(rng, tiny=True), feasible=True)
    data["max_tasks"] = [data["n_tasks"]] * data["n_agents"]
    loose = (Instance(data, solve_instance(FAMILY, data, ("max_tasks",))),)
    assert not is_binding(FAMILY, ("max_tasks",), loose)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
