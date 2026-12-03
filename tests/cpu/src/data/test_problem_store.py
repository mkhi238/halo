import json

import duckdb
import pytest

from src.data.families.base import INFEASIBLE, OPTIMAL, Instance, Problem, Result
from src.data.problem_store import PARADIGMS, ensure_paradigm_schema, write_problem

PROBLEM = Problem(
    "assignment",
    ("capacity",),
    (
        Instance({"n_agents": 1}, Result(OPTIMAL, 7, {"assign": [0]})),
        Instance({"n_agents": 2}, Result(INFEASIBLE, None, None)),
    ),
)


def test_every_paradigm_gets_the_three_tables():
    con = duckdb.connect()
    for paradigm in PARADIGMS:
        ensure_paradigm_schema(con, paradigm)
    tables = set(con.execute("SELECT schema_name, table_name FROM duckdb_tables()").fetchall())
    assert tables == {(p, t) for p in PARADIGMS for t in ("problems", "instances", "candidates")}


def test_unknown_paradigm_raises():
    with pytest.raises(ValueError, match="unknown paradigm"):
        ensure_paradigm_schema(duckdb.connect(), "sat")


def test_write_problem_round_trips():
    con = duckdb.connect()
    ensure_paradigm_schema(con, "cp")
    write_problem(con, "cp", "assignment-x", PROBLEM)
    family, constraints, source = con.execute("SELECT family, constraints, source FROM cp.problems").fetchone()
    assert (family, json.loads(constraints), source) == ("assignment", ["capacity"], "generated")
    rows = con.execute("SELECT instance_id, status, true_optimum FROM cp.instances ORDER BY instance_id").fetchall()
    assert rows == [("assignment-x-i0", OPTIMAL, 7), ("assignment-x-i1", INFEASIBLE, None)]


def test_duplicate_problem_id_raises():
    con = duckdb.connect()
    ensure_paradigm_schema(con, "milp")
    write_problem(con, "milp", "p", PROBLEM)
    with pytest.raises(duckdb.ConstraintException):
        write_problem(con, "milp", "p", PROBLEM)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
