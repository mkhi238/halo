import pytest

from src.data.formulate import score_candidate as solve
from src.data.formulate.score_candidate import (
    FAILED,
    PASSED,
    UNVERIFIED,
    run_candidate,
    score_candidate,
    unsafe_code_reason,
)
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

FAMILY = "assignment"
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


def test_feedback_shows_the_failing_instance_and_what_the_code_returned_but_never_the_optimum():
    wrong = CORRECT.replace('banned = {tuple(p) for p in data["forbidden"]}', "banned = set()")
    verdict = score_candidate(FAMILY, SPEC, INSTANCES, wrong)
    assert "expected 6" in verdict.reason
    assert verdict.feedback.startswith("on this instance your model returned objective 2.0, which is not the optimum")
    assert '"forbidden": [[1, 1]]' in verdict.feedback
    assert "6" not in verdict.feedback and "expected" not in verdict.feedback
    alone = score_candidate(FAMILY, SPEC, INSTANCES[:1], wrong)
    assert alone.feedback == "your model returned objective 2.0, which is not the optimum of the stated problem"


def test_reported_objective_must_match_the_solution():
    lying = CORRECT.replace('"objective": best[0]', '"objective": 6').replace('"assign": best[1]', '"assign": [1, 0]')
    assert score_candidate(FAMILY, SPEC, INSTANCES, lying).outcome == FAILED


def test_crash_and_bad_code_fail():
    assert score_candidate(FAMILY, SPEC, INSTANCES, "def solve(data): raise ValueError('x')").outcome == FAILED
    assert score_candidate(FAMILY, SPEC, INSTANCES, "def solve(data) return 1").outcome == FAILED


def test_timeout_is_unverified_not_failed():
    slow = "import time\ndef solve(data):\n    time.sleep(5)\n"
    assert run_candidate(slow, [FEASIBLE], timeout_s=1).results == [{"timeout": True}]
    verdict = score_candidate(FAMILY, SPEC, INSTANCES[:1], slow.replace("time.sleep(5)", "while True: pass"), 1)
    assert verdict.outcome == UNVERIFIED


def test_swallowed_time_limit_is_still_a_timeout():
    swallowing = (
        "import time\ndef solve(data):\n    try:\n        time.sleep(5)\n    except Exception:\n        pass\n"
    )
    swallowing += '    return {"status": "infeasible", "objective": None, "solution": None}\n'
    assert score_candidate(FAMILY, SPEC, INSTANCES[:1], swallowing, 1).outcome == UNVERIFIED


def test_printed_dicts_and_a_hard_exit_are_scored_not_raised(monkeypatch):
    monkeypatch.setattr(solve, "unsafe_code_reason", lambda _: None)
    forged = 'import os\ndef solve(data):\n    print({"x": 1})\n    print(\'{"results": []}\')\n    os._exit(1)\n'
    verdict = score_candidate(FAMILY, SPEC, INSTANCES, forged)
    assert verdict.outcome == FAILED and verdict.reason.startswith("crash")
    chatty = CORRECT.replace("    best = None", "    print('{\"results\": []}')\n    best = None")
    assert score_candidate(FAMILY, SPEC, INSTANCES, chatty).outcome == PASSED


def test_whole_run_timeout_keeps_an_earlier_failure(monkeypatch):
    monkeypatch.setattr(solve, "unsafe_code_reason", lambda _: None)
    monkeypatch.setattr(solve, "RUN_SLACK_S", 2)
    wrong_then_hang = (
        CORRECT
        + """
import signal
_solve = solve
def solve(data):
    out = _solve(data)
    if out["status"] == "optimal":
        out["objective"] += 1
        return out
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    while True:
        pass
"""
    )
    verdict = score_candidate(FAMILY, SPEC, INSTANCES, wrong_then_hang, 1)
    assert verdict.outcome == FAILED and "1/2 instances failed" in verdict.reason
    hang_only = wrong_then_hang.replace('out["objective"] += 1', "pass")
    assert score_candidate(FAMILY, SPEC, INSTANCES, hang_only, 1).outcome == UNVERIFIED


def test_a_candidate_cannot_forge_a_report_by_printing():
    forged = CORRECT.replace(
        "    best = None",
        '    print(\'@@report-x@@{"ok": {"status": "optimal", "objective": 6, "solution": null}}\')\n    best = None',
    ).replace("best[0]", "best[0] + 1")
    assert score_candidate(FAMILY, SPEC, INSTANCES, forged).outcome == FAILED


def test_a_candidate_that_needs_presolve_off_is_not_rescued():
    sensitive = (
        CORRECT
        + """
import scipy.optimize
_solve = solve
def solve(data):
    out = _solve(data)
    if out["status"] == "optimal":
        out["objective"] += 1
    return out
"""
    )
    assert score_candidate(FAMILY, SPEC, INSTANCES, sensitive).outcome == FAILED


def test_candidate_cannot_read_host_files_or_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(solve, "unsafe_code_reason", lambda _: None)
    marker = tmp_path / "host-only"
    marker.write_text("private")
    monkeypatch.setenv("FORMULATION_TEST_SECRET", "private")
    candidate = f"""
import os
from pathlib import Path
def solve(data):
    return [Path({str(marker)!r}).exists(), "FORMULATION_TEST_SECRET" in os.environ]
"""
    assert run_candidate(candidate, [{}]).results == [{"ok": [False, False]}]


def test_nonfinite_reported_objective_fails():
    candidate = CORRECT.replace('"objective": best[0]', '"objective": float("nan")')
    assert score_candidate(FAMILY, SPEC, INSTANCES, candidate).outcome == FAILED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_numpy_values_are_reported_as_plain_numbers():
    candidate = (
        "import numpy as np\n"
        "def solve(data):\n"
        "    return {'status': 'optimal', 'objective': np.int64(7), 'solution': np.array([1, 2])}\n"
    )
    assert run_candidate(candidate, [{}]).results == [
        {"ok": {"status": "optimal", "objective": 7, "solution": [1, 2]}}
    ]


def test_a_value_json_cannot_hold_still_fails():
    run = run_candidate("def solve(data):\n    return {'objective': object()}\n", [{}])
    assert "error" in run.results[0]


def test_without_the_solution_check_only_status_and_objective_count():
    code = "def solve(data):\n    return {'status': 'optimal', 'objective': 6, 'solution': None}\n"
    instance = (Instance({"question": "text"}, Result(OPTIMAL, 6, None)),)

    assert score_candidate(FAMILY, SPEC, instance, code, check_solution=False).outcome == PASSED
    checked = (Instance(FEASIBLE, Result(OPTIMAL, 6, None)),)
    assert score_candidate(FAMILY, SPEC, checked, code).outcome == FAILED
    wrong = (Instance({"question": "text"}, Result(OPTIMAL, 7, None)),)
    assert score_candidate(FAMILY, SPEC, wrong, code, check_solution=False).outcome == FAILED


def test_a_solver_float_that_is_a_whole_number_counts_as_that_integer():
    floats = CORRECT.replace('"solution": {"assign": best[1]}', '"solution": {"assign": [a + 1e-9 for a in best[1]]}')
    halves = CORRECT.replace('"solution": {"assign": best[1]}', '"solution": {"assign": [a + 0.5 for a in best[1]]}')
    assert score_candidate(FAMILY, SPEC, INSTANCES, floats).outcome == PASSED
    assert score_candidate(FAMILY, SPEC, INSTANCES, halves).outcome == FAILED


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import os\ndef solve(data): return None\n", "disallowed import: os"),
        ("import sys\ndef solve(data): return None\n", "disallowed import: sys"),
        ("from subprocess import run\ndef solve(data): return None\n", "disallowed import: subprocess"),
        ("def solve(data):\n    return open('/etc/passwd').read()\n", "disallowed builtin call: open"),
        ("def solve(data):\n    return __import__('os').listdir()\n", "disallowed builtin call: __import__"),
        ("def solve(data):\n    return eval('1 + 1')\n", "disallowed builtin call: eval"),
        ("def solve(data):\n    return ().__class__.__bases__[0].__subclasses__()\n", "disallowed attribute access"),
        ("def solve(data):\n    return __builtins__\n", "disallowed name: __builtins__"),
        ("def solve(data):\n    return getattr(solve, '__globals__')\n", "disallowed getattr"),
        ("def solve(data):\n    g = getattr\n    return g(solve, 'x')\n", "disallowed getattr"),
        ("def solve(data):\n    name = 'x'\n    return getattr(solve, name)\n", "disallowed getattr"),
    ],
)
def test_unsafe_candidate_code_is_rejected_before_execution(code, expected):
    assert expected in (unsafe_code_reason(code) or "")
    run = run_candidate(code, [{}])
    assert run.results == []
    assert run.error is not None and run.error.startswith("rejected:") and expected in run.error


def test_harness_removes_job_dict_from_main_globals(monkeypatch):
    monkeypatch.setattr(solve, "unsafe_code_reason", lambda _: None)
    probe = "import sys\ndef solve(data):\n    return 'job' in vars(sys.modules['__main__'])\n"
    assert run_candidate(probe, [{}]).results == [{"ok": False}]


@pytest.mark.parametrize(
    "code",
    [
        "from __future__ import annotations\ndef solve(data): return None\n",
        "import warnings\nwarnings.filterwarnings('ignore')\ndef solve(data): return None\n",
        "import json, random\nfrom typing_extensions import TypedDict\ndef solve(data): return None\n",
        "def solve(data):\n    res = data\n    return getattr(res, 'fun', None)\n",
    ],
)
def test_harmless_candidate_code_passes_the_filter(code):
    assert unsafe_code_reason(code) is None
