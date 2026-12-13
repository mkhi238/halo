import json

import duckdb
import pytest

from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL
from src.data.problem_frameworks.problem_store import (
    ensure_problem_frameworks,
    get_grading_instances,
    get_instances,
    stored_spec,
    write_problem,
    write_rule_instances,
)
from src.data.problem_samples.sample_store import ensure_problem_samples

PROBLEM = Problem(
    "assignment",
    Spec("min_cost", ("capacity",)),
    (
        Instance({"n_agents": 1}, Result(OPTIMAL, 7, {"assign": [0]})),
        Instance({"n_agents": 2}, Result(INFEASIBLE, None, None)),
    ),
)


def test_the_two_schemas_get_their_tables():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    tables = set(con.execute("SELECT schema_name, table_name FROM duckdb_tables()").fetchall())
    assert tables == {
        ("problem_frameworks", "problems"),
        ("problem_frameworks", "instances"),
        ("problem_frameworks", "rule_instances"),
        ("problem_frameworks", "rule_coverage"),
        ("problem_samples", "descriptions"),
        ("problem_samples", "candidates"),
        ("problem_samples", "numbered_descriptions"),
        ("problem_samples", "numbered_candidates"),
        ("problem_samples", "verified_formulations"),
        ("problem_samples", "formulation_texts"),
        ("problem_samples", "reasoning_traces"),
        ("problem_samples", "failed_verifications"),
    }


def test_write_problem_stores_the_family_id_and_the_solved_instances():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    write_problem(con, "assignment-s1-00000", PROBLEM)
    row = con.execute(
        "SELECT family_id, family, objective, constraints::VARCHAR, source FROM problem_frameworks.problems"
    ).fetchone()
    assert row == ("ap", "assignment", "min_cost", '["capacity"]', "generated")
    instances = con.execute(
        "SELECT instance_id, data::VARCHAR, status, true_optimum, reference_solution::VARCHAR"
        " FROM problem_frameworks.instances ORDER BY instance_id"
    ).fetchall()
    assert instances == [
        ("assignment-s1-00000-i0", '{"n_agents": 1}', "optimal", 7, '{"assign": [0]}'),
        ("assignment-s1-00000-i1", '{"n_agents": 2}', "infeasible", None, None),
    ]
    assert [json.dumps(i.data) for i in get_instances(con, "assignment-s1-00000")] == [
        '{"n_agents": 1}',
        '{"n_agents": 2}',
    ]


def test_a_failed_write_leaves_no_partial_problem():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    write_problem(con, "assignment-s1-00000", PROBLEM)
    with pytest.raises(duckdb.ConstraintException):
        write_problem(con, "assignment-s1-00000", PROBLEM)
    assert con.execute("SELECT count(*) FROM problem_frameworks.problems").fetchone() == (1,)
    assert con.execute("SELECT count(*) FROM problem_frameworks.instances").fetchone() == (2,)


def test_grading_uses_the_stored_then_the_rule_instances_and_refuses_before_they_are_drawn():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    write_problem(con, "assignment-s1-00000", PROBLEM)
    with pytest.raises(LookupError):
        get_grading_instances(con, "assignment-s1-00000")
    extra = Instance({"n_agents": 3}, Result(OPTIMAL, 9, {"assign": [0, 1, 2]}))
    write_rule_instances(con, "assignment-s1-00000", (extra,), 12, 10)
    assert [i.data for i in get_grading_instances(con, "assignment-s1-00000")] == [
        {"n_agents": 1},
        {"n_agents": 2},
        {"n_agents": 3},
    ]
    assert con.execute("SELECT * FROM problem_frameworks.rule_coverage").fetchall() == [
        ("assignment-s1-00000", 1, 12, 10)
    ]


def test_a_stored_problem_reads_back_as_its_spec():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    write_problem(con, "p1", PROBLEM)
    row = con.execute("SELECT objective, constraints FROM problem_frameworks.problems").fetchone()
    assert stored_spec(*row) == PROBLEM.spec
