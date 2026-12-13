import json

import duckdb

from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.maintenance import audit_rows
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem
from src.data.problem_samples.sample_store import ensure_problem_samples

ROW = {
    "sample": "s",
    "numbered": True,
    "family": "knapsack",
    "rules": ["Maximize value."],
    "fields": ["value[i] is the value of item i"],
    "data": {"value": [3, 4]},
    "story": "Two items worth 3 and 4.",
    "code": "def solve(data): ...",
}


def test_numbered_rows_are_checked_for_numbers_and_analysis_generic_rows_for_neither():
    numbered = audit_rows.build_messages(ROW)[1]["content"]
    generic = audit_rows.build_messages({**ROW, "numbered": False})[1]["content"]

    assert '{"value": [3, 4]}' in numbered and "state every number correctly" in numbered and '"analysis"' in numbered
    assert '{"value": [3, 4]}' not in generic and "name every data field" in generic and '"analysis"' not in generic


def test_parse_verdict_needs_story_and_code_verdicts():
    good = 'Here: {"story": {"ok": true, "issues": []}, "code": {"ok": false, "issues": ["no budget"]}}'
    assert audit_rows.parse_verdict(good)["code"]["issues"] == ["no budget"]
    assert audit_rows.parse_verdict('{"story": {"ok": true}}') is None
    assert audit_rows.parse_verdict('{"story": {"ok": "yes"}, "code": {"ok": true}}') is None
    assert audit_rows.parse_verdict("no json") is None


def test_summarize_counts_each_failed_check_and_unreadable_verdicts():
    ok = {"ok": True, "issues": []}
    bad = {"ok": False, "issues": ["x"]}
    results = [
        {"numbered": True, "verdict": {"story": ok, "code": bad, "analysis": bad}},
        {"numbered": True, "verdict": {"story": ok, "code": ok, "analysis": ok}},
        {"numbered": False, "verdict": None},
        {"numbered": False, "verdict": {"story": bad, "code": ok}},
    ]
    assert audit_rows.summarize(results) == {
        "numbered": {"rows": 2, "code wrong": 1, "analysis wrong": 1, "any wrong": 1},
        "generic": {"rows": 2, "unjudged": 1, "story wrong": 1, "any wrong": 1},
    }


def test_rows_take_passed_milp_answers_with_the_true_rules():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    problem = Problem("knapsack", Spec("max_value", ()), (Instance({"value": [3]}, Result(OPTIMAL, 3, None)),))
    for problem_id in ("knapsack-s1-00000", "knapsack-s1-00001"):
        write_problem(con, problem_id, problem)
    con.execute("UPDATE problem_frameworks.problems SET split = 'train'")
    con.execute(
        "INSERT INTO problem_samples.descriptions (problem_id, variant, setting, style, model, text)"
        " VALUES ('knapsack-s1-00000', 0, 's', 's', 'm', 'generic story')"
    )
    con.execute(
        "INSERT INTO problem_samples.candidates (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome)"
        " VALUES ('c', 'knapsack-s1-00000', 0, 'milp', 0, 'm', 'generic code', 'passed')"
    )
    con.execute(
        "INSERT INTO problem_samples.numbered_descriptions (problem_id, data, true_optimum, setting, style, model, text)"
        " VALUES ('knapsack-s1-00001', ?, 3, 's', 's', 'm', 'numbered story')",
        [json.dumps({"value": [3]})],
    )
    con.executemany(
        "INSERT INTO problem_samples.numbered_candidates (candidate_id, problem_id, paradigm, attempt, model, code, outcome)"
        " VALUES (?, 'knapsack-s1-00001', 'milp', ?, 'm', ?, ?)",
        [("n0", 0, "first", "failed"), ("n1", 1, "second", "passed")],
    )

    rows = audit_rows._rows(con, 5, 5)

    assert [(r["sample"], r["numbered"], r["code"]) for r in rows] == [
        ("knapsack-s1-00001", True, "second"),
        ("knapsack-s1-00000/0", False, "generic code"),
    ]
    assert rows[0]["rules"][0] == audit_rows.FAMILIES["knapsack"].objective_text["max_value"]
