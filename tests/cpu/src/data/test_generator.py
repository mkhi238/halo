import numpy as np
import pytest

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import OPTIMAL, Instance, Spec
from src.data.generator import INSTANCES_PER_PROBLEM, generate_problem, is_binding, sample_spec
from src.data.ground_truth import solve_instance

FAMILY = AssignmentFamily()


def test_generated_problems_are_solved_and_binding(subtests):
    rng = np.random.default_rng(7)
    for index in range(8):
        with subtests.test(index=index):
            problem = generate_problem(rng, FAMILY, tiny=True)
            assert len(problem.instances) == INSTANCES_PER_PROBLEM
            assert any(i.result.status == OPTIMAL for i in problem.instances)
            assert problem.spec.objective in FAMILY.objectives
            for dropped in problem.spec.constraints:
                kept = Spec(problem.spec.objective, tuple(c for c in problem.spec.constraints if c != dropped))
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
    spec = Spec("min_cost", ("max_tasks",))
    data = FAMILY.sample(rng, spec, FAMILY.sample_size(rng, tiny=True), feasible=True)
    data["max_tasks"] = [data["n_tasks"]] * data["n_agents"]
    loose = (Instance(data, solve_instance(FAMILY, data, spec)),)
    assert not is_binding(FAMILY, spec, loose)


def test_spec_weights_towards_two_to_four_constraints():
    rng = np.random.default_rng(0)
    sizes = [len(sample_spec(rng, FAMILY).constraints) for _ in range(500)]
    assert min(sizes) >= 1
    assert 0.7 <= sum(2 <= s <= 4 for s in sizes) / len(sizes) <= 0.9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
