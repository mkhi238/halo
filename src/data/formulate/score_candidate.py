"""Run a candidate `solve(data)` formulation in a separate process on every instance and score it with the checker."""

from __future__ import annotations

import json
import math
import secrets
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

if TYPE_CHECKING:
    from src.data.generate_problem_framework.problem_types import Instance, Spec

INSTANCE_TIMEOUT_S = 20
MEMORY_LIMIT_BYTES = 4 * 1024**3
RUN_SLACK_S = 30
OUTPUT_LIMIT_BYTES = 8 * 1024**2
PASSED = "passed"
FAILED = "failed"
UNVERIFIED = "unverified"
WHOLE_RUN_TIMEOUT = "timeout: whole run"
HARNESS = r"""
import json, os, resource, signal, sys, traceback
job = json.loads(sys.stdin.read())
sys.path.extend(job["package_paths"])
resource.setrlimit(resource.RLIMIT_AS, (job["memory_limit"],) * 2)
resource.setrlimit(resource.RLIMIT_FSIZE, (job["output_limit"],) * 2)
out_stream = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
def report(entry):
    out_stream.write("\n" + job["marker"] + json.dumps(entry) + "\n")
    out_stream.flush()
fired = False
def _timeout(signum, frame):
    global fired
    fired = True
    raise TimeoutError("instance time limit")
signal.signal(signal.SIGALRM, _timeout)
try:
    scope = {"__name__": "candidate"}
    exec(compile(job["code"], "candidate.py", "exec"), scope)
    solve = scope["solve"]
except BaseException:
    report({"load_error": "load: " + traceback.format_exc(limit=3)[-1500:]})
    sys.exit(0)
for data in job["instances"]:
    fired = False
    signal.alarm(job["timeout"])
    try:
        out = solve(data)
        entry = {"ok": json.loads(json.dumps(out, default=lambda value: value.tolist()))}
    except BaseException:
        entry = {"error": traceback.format_exc(limit=3)[-1500:]}
    finally:
        signal.alarm(0)
    report({"timeout": True} if fired else entry)
"""


@dataclass(frozen=True)
class Verdict:
    outcome: str
    reason: str | None


@dataclass(frozen=True)
class CandidateRun:
    results: list[dict]
    error: str | None


@cache
def candidate_command() -> tuple[str, ...]:
    """Build the Linux isolation command or fail before executing model output."""
    executable = shutil.which("bwrap")
    if executable is None:
        raise RuntimeError("Candidate execution requires bubblewrap (bwrap) with user namespaces enabled")
    command = [
        executable,
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--size",
        str(64 * 1024**2),
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
    ]
    prefixes = tuple(Path(prefix) for prefix in dict.fromkeys((sys.base_prefix, sys.prefix)))
    runtime_roots = (*prefixes, Path("/usr"))
    for package in ("numpy", "scipy", "ortools", "pysat"):
        spec = find_spec(package)
        if (
            spec
            and spec.origin
            and not any(Path(spec.origin).resolve().is_relative_to(root) for root in runtime_roots)
        ):
            raise RuntimeError(
                "Candidate dependencies must be inside the Python environment. Use uv with --link-mode copy."
            )
    for path in prefixes:
        if not path.is_relative_to("/usr"):
            command.extend(("--ro-bind", str(path), str(path)))
    return (*command, "--", str(Path(sys.executable).resolve()), "-I", "-c", HARNESS)


def run_candidate(code: str, instances: list[dict], timeout_s: int = INSTANCE_TIMEOUT_S) -> CandidateRun:
    """Raw outputs of the instances the candidate finished, and why it stopped early if it did."""
    marker = f"@@report-{secrets.token_hex(16)}@@"
    job = json.dumps(
        {
            "code": code,
            "instances": instances,
            "timeout": timeout_s,
            "marker": marker,
            "memory_limit": MEMORY_LIMIT_BYTES,
            "output_limit": OUTPUT_LIMIT_BYTES,
            "package_paths": list(dict.fromkeys(sysconfig.get_path(name) for name in ("purelib", "platlib"))),
        }
    )
    with TemporaryFile() as stdout_file, TemporaryFile() as stderr_file:
        try:
            completed = subprocess.run(
                candidate_command(),
                input=job,
                stdout=stdout_file,
                stderr=stderr_file,
                text=True,
                timeout=timeout_s * len(instances) + RUN_SLACK_S,
                check=False,
            )
            error = None
        except subprocess.TimeoutExpired:
            completed = None
            error = WHOLE_RUN_TIMEOUT
        stdout_file.seek(0)
        stdout = stdout_file.read(OUTPUT_LIMIT_BYTES).decode(errors="replace")
        stderr_file.seek(max(0, stderr_file.tell() - 1500))
        stderr = stderr_file.read(1500).decode(errors="replace")
        if stderr.startswith("bwrap:"):
            raise RuntimeError(f"Candidate sandbox could not start: {stderr.strip()}")
    try:
        entries = [json.loads(line[len(marker) :]) for line in stdout.splitlines() if line.startswith(marker)]
    except json.JSONDecodeError:
        return CandidateRun([], "harness report unreadable")
    if entries and "load_error" in entries[0]:
        return CandidateRun([], entries[0]["load_error"])
    if len(entries) > len(instances):
        return CandidateRun([], "harness report has more results than instances")
    if completed is not None and (completed.returncode or len(entries) < len(instances)):
        error = f"crash: exit {completed.returncode}: {stderr}"
    return CandidateRun(entries, error)


def _score_one(family: str, spec: Spec, instance: Instance, raw: dict) -> Verdict:
    if "timeout" in raw:
        return Verdict(UNVERIFIED, "timeout")
    if "error" in raw:
        return Verdict(FAILED, f"error: {raw['error']}")
    if "ok" not in raw:
        return Verdict(FAILED, f"malformed harness entry: {str(raw)[:200]}")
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
    if not math.isfinite(objective) or abs(objective - expected.objective) > 1e-6 * (abs(expected.objective) + 1):
        return Verdict(FAILED, f"objective {objective}, expected {expected.objective}")
    checked = CHECKERS[family](instance.data, spec, out.get("solution"))
    if checked is None:
        return Verdict(FAILED, "solution violates a constraint or is malformed")
    if checked != expected.objective:
        return Verdict(FAILED, f"solution's objective {checked} does not match the reported one")
    return Verdict(PASSED, None)


def score_candidate(
    family: str, spec: Spec, instances: tuple[Instance, ...], code: str, timeout_s: int = INSTANCE_TIMEOUT_S
) -> Verdict:
    """Failed if any finished instance fails; else unverified on a timeout; else passed under default solver settings."""
    run = run_candidate(code, [i.data for i in instances], timeout_s)
    verdicts = [_score_one(family, spec, i, r) for i, r in zip(instances, run.results, strict=False)]
    failed = [v for v in verdicts if v.outcome == FAILED]
    if failed:
        return Verdict(FAILED, f"{len(failed)}/{len(instances)} instances failed; first: {failed[0].reason}")
    if run.error is not None:
        return Verdict(UNVERIFIED if run.error == WHOLE_RUN_TIMEOUT else FAILED, run.error[:1500])
    if any(v.outcome == UNVERIFIED for v in verdicts):
        return Verdict(UNVERIFIED, "timeout on some instance")
    return Verdict(PASSED, None)
