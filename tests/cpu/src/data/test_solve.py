import pytest

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import INFEASIBLE, OPTIMAL, Instance, Result, Spec
from src.data.solve import FAILED, PASSED, UNVERIFIED, run_candidate, score_candidate

FAMILY = AssignmentFamily()
SPEC = Spec("min_cost", ("forbidden",))
FEASIBLE = {"n_agents": 2, "n_tasks": 2, "cost": [[1, 5], [4, 1]], "forbidden": [[1, 1]]}
INFEASIBLE_DATA = {"n_agents": 2, "n_tasks": 2, "cost": [[1, 5], [4, 1]], "forbidden": [[0, 1], [1, 1]]}
INSTANCES = (
    Instance(FEASIBLE, Result(OPTIMAL, 6, None)),
    Instance(INFEASIBLE_DATA, Result(INFEASIBLE, None, None)),
)
CORRECT = """
import itertools
def solve(data):
    best = None
    banned = {tuple(p) for p in data["forbidden"]}
    for assign in itertools.product(range(data["n_agents"]), repeat=data["n_tasks"]):
        if any((a, t) in banned for t, a in enumerate(assign)):
            continue
        value = sum(data["cost"][a][t] for t, a in enumerate(assign))
        if best is None or value < best[0]:
            best = (value, list(assign))
    if best is None:
        return {"status": "infeasible", "objective": None, "solution": None}
    return {"status": "optimal", "objective": best[0], "solution": {"assign": best[1]}}
"""


def test_correct_formulation_passes():
    assert score_candidate(FAMILY, SPEC, INSTANCES, CORRECT).outcome == PASSED


def test_ignoring_a_constraint_fails():
    wrong = CORRECT.replace('banned = {tuple(p) for p in data["forbidden"]}', "banned = set()")
    verdict = score_candidate(FAMILY, SPEC, INSTANCES, wrong)
    assert verdict.outcome == FAILED


def test_reported_objective_must_match_the_solution():
    lying = CORRECT.replace('"objective": best[0]', '"objective": 6').replace('"assign": best[1]', '"assign": [1, 0]')
    assert score_candidate(FAMILY, SPEC, INSTANCES, lying).outcome == FAILED


def test_crash_and_bad_code_fail():
    assert score_candidate(FAMILY, SPEC, INSTANCES, "def solve(data): raise ValueError('x')").outcome == FAILED
    assert score_candidate(FAMILY, SPEC, INSTANCES, "def solve(data) return 1").outcome == FAILED


def test_timeout_is_unverified_not_failed():
    slow = "import time\ndef solve(data):\n    time.sleep(5)\n"
    assert run_candidate(slow, [FEASIBLE], timeout_s=1) == [{"timeout": True}]
    verdict = score_candidate(FAMILY, SPEC, INSTANCES[:1], slow.replace("time.sleep(5)", "while True: pass"), 1)
    assert verdict.outcome == UNVERIFIED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
