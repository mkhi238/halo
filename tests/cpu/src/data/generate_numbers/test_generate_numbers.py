import json
from dataclasses import replace

import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES, generate_numbers
from src.data.generate_numbers.generate_numbers import INSTANCES_PER_PROBLEM, generate_problem, is_binding
from src.data.generate_problem_framework import generate_problem_framework
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.generate_problem_framework import sample_family, sample_spec
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.data.paradigms.ground_truth import ReferenceDisagreement, solve_instance
from src.data.paradigms.solver_status import OPTIMAL

FAMILY = FAMILIES["assignment"]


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
                relaxed = [solve_instance(FAMILY.name, i.data, kept) for i in problem.instances]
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
    numbers = NUMBER_MODULES[FAMILY.name]
    data = numbers.sample(rng, spec, numbers.sample_size(rng, tiny=True), feasible=True)
    data["max_tasks"] = [data["n_tasks"]] * data["n_agents"]
    loose = (Instance(data, solve_instance(FAMILY.name, data, spec)),)
    assert not is_binding(FAMILY, spec, loose)


def test_spec_weights_towards_two_to_four_constraints():
    rng = np.random.default_rng(0)
    sizes = [len(sample_spec(rng, FAMILY).constraints) for _ in range(500)]
    assert min(sizes) >= 1
    assert 0.7 <= sum(2 <= s <= 4 for s in sizes) / len(sizes) <= 0.9


@pytest.mark.parametrize("error", [TimeoutError("limit"), ReferenceDisagreement("MILP 1 vs CP 2")])
def test_a_failed_reference_solve_redraws_instead_of_stopping(monkeypatch, error):
    failures = [error]

    def flaky(family, data, spec):
        if failures:
            raise failures.pop()
        return solve_instance(family, data, spec)

    monkeypatch.setattr(generate_numbers, "solve_instance", flaky)
    problem = generate_problem(np.random.default_rng(3), FAMILY, tiny=True)
    assert not failures
    assert len(problem.instances) == INSTANCES_PER_PROBLEM


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_every_family_samples_json_storable_data(name):
    family, numbers, rng = FAMILIES[name], NUMBER_MODULES[name], np.random.default_rng(0)
    for objective in family.objectives:
        spec = Spec(objective, family.constraints)
        for tiny in (True, False):
            for feasible in (True, False) if numbers.supports_infeasible(spec) else (True,):
                json.dumps(numbers.sample(rng, spec, numbers.sample_size(rng, tiny), feasible))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_sample_family_follows_the_weights_in_families_json(monkeypatch):
    weighted = {name: replace(info, weight=1 if name == "knapsack" else 0) for name, info in FAMILIES.items()}
    monkeypatch.setattr(generate_problem_framework, "FAMILIES", weighted)
    rng = np.random.default_rng(0)
    assert {sample_family(rng).name for _ in range(50)} == {"knapsack"}


def test_binding_rules_counts_the_rules_whose_drop_changes_this_instance(monkeypatch):
    instance = Instance({}, Result(OPTIMAL, 10, None))
    spec = Spec("min_cost", ("a", "b"))
    optimum = {("b",): 12, ("a",): 10}
    monkeypatch.setattr(
        generate_numbers, "solve_instance", lambda name, data, kept: Result(OPTIMAL, optimum[kept.constraints], None)
    )

    assert generate_numbers.binding_rules(FAMILY, spec, instance) == 1
    optimum[("a",)] = 11
    assert generate_numbers.binding_rules(FAMILY, spec, instance) == 2
