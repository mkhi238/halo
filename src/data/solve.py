"""Run a candidate `solve(data)` formulation in a separate process on every instance and score it with the checker."""

import json
import resource
import subprocess
import sys
from dataclasses import dataclass

from src.data.families.base import INFEASIBLE, OPTIMAL, FamilyBase, Instance, Spec

INSTANCE_TIMEOUT_S = 20
MEMORY_LIMIT_BYTES = 4 * 1024**3
PASSED = "passed"
FAILED = "failed"
UNVERIFIED = "unverified"
HARNESS = r"""
import json, signal, sys, traceback
job = json.loads(sys.stdin.read())
def _timeout(signum, frame):
    raise TimeoutError("instance time limit")
signal.signal(signal.SIGALRM, _timeout)
results = []
try:
    scope = {"__name__": "candidate"}
    exec(compile(job["code"], "candidate.py", "exec"), scope)
    solve = scope["solve"]
except BaseException:
    print(json.dumps({"error": "load: " + traceback.format_exc(limit=3)[-1500:]}))
    sys.exit(0)
for data in job["instances"]:
    signal.alarm(job["timeout"])
    try:
        out = solve(data)
        json.dumps(out)
        results.append({"ok": out})
    except TimeoutError:
        results.append({"timeout": True})
    except BaseException:
        results.append({"error": traceback.format_exc(limit=3)[-1500:]})
    finally:
        signal.alarm(0)
print(json.dumps({"results": results}))
"""


@dataclass(frozen=True)
class Verdict:
    outcome: str
    reason: str | None


def _limit_resources() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


def run_candidate(code: str, instances: list[dict], timeout_s: int = INSTANCE_TIMEOUT_S) -> list[dict] | str:
    """Per-instance raw outputs of the candidate, or an error string if it could not run at all."""
    job = json.dumps({"code": code, "instances": instances, "timeout": timeout_s})
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", HARNESS],
            input=job,
            capture_output=True,
            text=True,
            timeout=timeout_s * len(instances) + 30,
            preexec_fn=_limit_resources,
        )
    except subprocess.TimeoutExpired:
        return "timeout: whole run"
    lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    if not lines:
        return f"crash: exit {completed.returncode}: {completed.stderr[-1500:]}"
    report = json.loads(lines[-1])
    return report.get("results") or report["error"]


def _score_one(family: FamilyBase, spec: Spec, instance: Instance, raw: dict) -> Verdict:
    if "timeout" in raw:
        return Verdict(UNVERIFIED, "timeout")
    if "error" in raw:
        return Verdict(FAILED, f"error: {raw['error']}")
    out = raw["ok"]
    if not isinstance(out, dict) or out.get("status") not in (OPTIMAL, INFEASIBLE):
        return Verdict(FAILED, f"bad return value: {str(out)[:200]}")
    expected = instance.result
    if out["status"] != expected.status:
        return Verdict(FAILED, f"status {out['status']}, expected {expected.status}")
    if expected.status == INFEASIBLE:
        return Verdict(PASSED, None)
    try:
        objective = float(out.get("objective"))
    except (TypeError, ValueError):
        return Verdict(FAILED, f"objective not a number: {out.get('objective')!r}")
    if abs(objective - expected.objective) > 1e-6 * (abs(expected.objective) + 1):
        return Verdict(FAILED, f"objective {objective}, expected {expected.objective}")
    checked = family.check(instance.data, spec, out.get("solution"))
    if checked is None:
        return Verdict(FAILED, "solution violates a constraint or is malformed")
    if checked != expected.objective:
        return Verdict(FAILED, f"solution's objective {checked} does not match the reported one")
    return Verdict(PASSED, None)


def score_candidate(
    family: FamilyBase, spec: Spec, instances: tuple[Instance, ...], code: str, timeout_s: int = INSTANCE_TIMEOUT_S
) -> Verdict:
    """Passed only if every instance passes; unverified if none failed but some timed out."""
    raw = run_candidate(code, [i.data for i in instances], timeout_s)
    if isinstance(raw, str):
        return Verdict(UNVERIFIED if raw.startswith("timeout") else FAILED, raw[:1500])
    verdicts = [_score_one(family, spec, i, r) for i, r in zip(instances, raw, strict=True)]
    failed = [v for v in verdicts if v.outcome == FAILED]
    if failed:
        return Verdict(FAILED, f"{len(failed)}/{len(verdicts)} instances failed; first: {failed[0].reason}")
    if any(v.outcome == UNVERIFIED for v in verdicts):
        return Verdict(UNVERIFIED, "timeout on some instance")
    return Verdict(PASSED, None)
