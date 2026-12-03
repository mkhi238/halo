import pytest

from src.data.describe import build_messages, missing_formulas, missing_keys, problem_brief
from src.data.families import FAMILIES
from src.data.families.base import Spec
from src.data.families.shared import SHARED_CONSTRAINTS, SHARED_TEXT


def test_every_family_describes_every_objective_constraint_and_solution(subtests):
    assert FAMILIES
    assert set(SHARED_TEXT) == set(SHARED_CONSTRAINTS)
    for name, family in FAMILIES.items():
        with subtests.test(family=name):
            assert set(family.objective_text) == set(family.objectives)
            assert set(family.constraint_text) == set(family.constraints) - set(SHARED_CONSTRAINTS)
            assert family.settings and family.choice_text and family.solution_text


def test_brief_puts_the_objective_first_and_covers_every_field():
    family = FAMILIES["assignment"]
    rules, fields = problem_brief(
        family, Spec("max_profit", ("conflicts", "budget")), ["n_agents", "n_tasks", "profit", "conflicts", "shared"]
    )
    assert rules[:2] == [family.objective_text["max_profit"], family.constraint_text["conflicts"]]
    assert family.choice_text in rules[2]
    assert rules[3:] == [SHARED_TEXT["budget"]]
    assert len(fields) == 5
    assert family.choice_text in fields[-1]
    user = build_messages("a setting", "a style", rules, fields)[1]["content"]
    assert all(r in user for r in rules)


def test_missing_keys():
    assert missing_keys("uses `cost[a][t]` and `n_agents`", ["cost", "n_agents", "load"]) == ["load"]


def test_missing_formulas_only_with_shared_rules():
    choice = FAMILIES["assignment"].choice_text
    keys = ["cost", "shared"]
    assert missing_formulas("choice i means task i % n_tasks to agent i//n_tasks", choice, keys) == []
    assert missing_formulas("choice i means task i % n_tasks", choice, keys) == ["i // n_tasks"]
    assert missing_formulas("no formulas", choice, ["cost"]) == []
    assert missing_formulas("no formulas", FAMILIES["knapsack"].choice_text, keys) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
