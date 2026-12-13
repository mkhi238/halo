from functools import partial

import duckdb
import pytest

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS
from src.data.generate_problem_framework.family_catalog import FAMILIES, SHARED_TEXT
from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.llm.llm import Reply
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.story import describe
from src.data.story.describe import build_messages, missing_formulas, missing_keys, missing_numbers, problem_brief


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
    user = build_messages("a setting", "a style", rules, fields, True)[1]["content"]
    assert all(r in user for r in rules)


def test_the_choice_index_requirement_is_asked_only_of_a_problem_with_shared_data():
    with_shared = build_messages("a setting", "a style", ["rule"], ["field"], True)[1]["content"]
    without = build_messages("a setting", "a style", ["rule"], ["field"], False)[1]["content"]
    assert "`shared`" in with_shared and "choice index" in with_shared
    assert "shared" not in without and "choice index" not in without


def test_missing_keys():
    assert missing_keys("uses `cost[a][t]` and `n_agents`", ["cost", "n_agents", "load"]) == ["load"]
    assert missing_keys("only `fixed_cost[a]` and a heavy workload", ["cost", "load"]) == ["cost", "load"]


def test_missing_formulas_only_with_shared_rules():
    choice = FAMILIES["assignment"].choice_text
    keys = ["cost", "shared"]
    assert missing_formulas("choice i means task i % n_tasks to agent i//n_tasks", choice, keys) == []
    assert missing_formulas("choice i means task i % n_tasks", choice, keys) == ["i // n_tasks"]
    assert missing_formulas("no formulas", choice, ["cost"]) == []
    assert missing_formulas("no formulas", FAMILIES["knapsack"].choice_text, keys) == []


def test_missing_numbers_reads_separators_and_decimals_and_skips_booleans():
    data = {"n": 3, "cost": [[1000, 0.35], [12.0, 7]], "flag": True, "shared": {"k": 2}}
    assert missing_numbers("3 sites; costs 1,000 and 0.35, then 12 and 7; at least 2.", data) == []
    assert missing_numbers("3 sites; costs 1,000 and 35%, then 12 and 7.", data) == [0.35, 2.0]


def test_pick_instance_takes_the_optimal_instance_where_most_rules_matter_smallest_on_a_tie(monkeypatch):
    big, small = (
        Instance({"v": [1, 2, 3, 4]}, Result(OPTIMAL, 1, None)),
        Instance({"v": [1, 2]}, Result(OPTIMAL, 1, None)),
    )
    infeasible = Instance({"v": [9]}, Result(INFEASIBLE, None, None))
    pick = partial(describe.pick_instance, FAMILIES["knapsack"], Spec("max_value", ()))
    monkeypatch.setattr(describe, "binding_rules", lambda family, spec, instance: 2)
    assert pick([big, small, infeasible]) is small
    monkeypatch.setattr(describe, "binding_rules", lambda family, spec, instance: 3 if instance is big else 1)
    assert pick([big, small, infeasible]) is big
    assert pick([infeasible]) is None


def test_choice_indices_are_decoded_into_each_familys_decision():
    data = {
        "n_tasks": 5,
        "shared": {"implies": [[7, 3]], "at_most_k": {"group": [0, 6], "k": 1}, "excludes": [[1, 2]]},
    }
    rules = describe.choice_rules(FAMILIES["assignment"], Spec("min_cost", ("implies", "at_most_k")), data)
    assert rules == [
        "If the plan includes giving task 2 to agent 1, it must also include giving task 3 to agent 0.",
        "At most 1 of these may happen: giving task 0 to agent 0; giving task 1 to agent 1.",
    ]


def test_every_choice_family_decodes_every_choice_rule(subtests):
    shared = {kind: [[0, 1]] for kind in ("implies", "excludes", "either_or")}
    shared |= {kind: {"group": [0, 1, 2], "k": 1} for kind in ("at_most_k", "at_least_k")}
    shared["budget"] = {"weight": [4, 5], "limit": 6}
    assert set(shared) == set(SHARED_CONSTRAINTS)
    for name, family in FAMILIES.items():
        if not family.takes_choice_constraints:
            continue
        with subtests.test(family=name):
            data = {"shared": shared} | ({family.choice_divisor: 2} if family.choice_divisor else {})
            rules = describe.choice_rules(family, Spec(family.objectives[0], SHARED_CONSTRAINTS), data)
            assert len(rules) == len(shared)
            assert not any(word in rule for rule in rules for word in ("{", "choice", "//", "%"))


def test_a_numbers_brief_carries_no_choice_indices_or_formulas():
    data = {"n_tasks": 5, "cost": [[1]], "shared": {"implies": [[7, 3]]}}
    rules, fields, plain = describe.numbers_brief(FAMILIES["assignment"], Spec("min_cost", ("implies",)), data)
    text = " ".join(rules + fields)
    assert "shared" not in text and "i % n_tasks" not in text and "giving task 2 to agent 1" in text
    assert plain == {"n_tasks": 5, "cost": [[1]]}


def test_named_keys_catches_indexed_and_snake_case_keys_only():
    keys = ["cost", "capacity", "max_items", "shared"]
    assert describe.named_keys("each van has capacity 65 and cost 3", keys) == []
    assert describe.named_keys("cost[a][t] is the price; max_items is 5; shared['k'] is 2", keys) == [
        "cost",
        "max_items",
        "shared",
    ]


def test_numbered_request_carries_the_rules_and_the_numbers():
    user = describe.build_numbers_messages("a farm", "an email", ["rule one"], ["field one"], {"cost": [4, 5]})[1]
    assert "rule one" in user["content"] and '{"cost": [4, 5]}' in user["content"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_only_train_problems_without_a_numbered_story_are_pending():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    problem = Problem("knapsack", Spec("max_value", ()), (Instance({"v": [1]}, Result(OPTIMAL, 1, None)),))
    for problem_id, split in (
        ("knapsack-s1-00000", "train"),
        ("knapsack-s1-00001", "eval"),
        ("knapsack-s1-00002", "train"),
    ):
        write_problem(con, problem_id, problem)
        con.execute("UPDATE problem_frameworks.problems SET split = ? WHERE problem_id = ?", [split, problem_id])
    con.execute(
        "INSERT INTO problem_samples.numbered_descriptions (problem_id, data, true_optimum, setting, style, model, text)"
        " VALUES ('knapsack-s1-00002', '{}', 1, 's', 'st', 'm', 't')"
    )
    pending = describe._pending_numbered(con, 10, None)
    assert [row[0] for row in pending] == ["knapsack-s1-00000"]
    assert describe._pending_numbered(con, 10, ["blending"]) == []


def test_objective_field_overrides_name_real_objectives_and_fields():
    for family in FAMILIES.values():
        for objective, fields in family.objective_field_text.items():
            assert objective in family.objectives
            assert set(fields) <= set(family.field_text)


def test_a_profit_brief_states_demand_as_a_ceiling_and_a_cost_brief_as_a_requirement():
    family = FAMILIES["transportation"]
    _, profit = problem_brief(family, Spec("max_profit", ()), ["demand"])
    _, cost = problem_brief(family, Spec("min_cost", ()), ["demand"])
    assert "anything from 0 to demand[c]" in profit[0]
    assert "exactly demand[c]" in cost[0]
    assert "exactly" not in profit[0]


def test_a_flawed_story_is_requested_again_and_its_cost_counts_every_attempt(monkeypatch):
    texts = iter(["bad", "bad", "good"])
    monkeypatch.setattr(describe, "chat", lambda *args, **kwargs: Reply(next(texts), 10, 20, 0.5, "stop"))
    reply = describe.accepted_reply("p", [], 100, lambda text: {"flaw": text == "bad"})
    assert (reply.text, reply.tokens_in, reply.tokens_out, reply.cost_usd) == ("good", 30, 60, 1.5)


def test_a_story_flawed_on_every_attempt_is_dropped_after_the_last(monkeypatch):
    calls = []
    monkeypatch.setattr(describe, "chat", lambda *args, **kwargs: calls.append(1) or Reply("bad", 1, 1, 0.1, "stop"))
    assert describe.accepted_reply("p", [], 100, lambda text: {"flaw": True}) is None
    assert len(calls) == describe.STORY_ATTEMPTS
