"""Run a candidate `solve(data)` formulation in a separate process on every instance and score it with the checker."""

from __future__ import annotations

import ast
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

from src.data.generate_problem_framework.problem_types import same_objective
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

if TYPE_CHECKING:
    from src.data.generate_problem_framework.problem_types import Instance, Spec

INSTANCE_TIMEOUT_S = 20
FEEDBACK_DATA_CHARS = 3000
MEMORY_LIMIT_BYTES = 4 * 1024**3
RUN_SLACK_S = 30
OUTPUT_LIMIT_BYTES = 8 * 1024**2
INTEGRAL_TOLERANCE = 1e-6
PASSED = "passed"
FAILED = "failed"
UNVERIFIED = "unverified"
WHOLE_RUN_TIMEOUT = "timeout: whole run"
REJECTED = "rejected: "
SOLUTION_CHECK_FAILED = "solution violates a constraint or is malformed"
ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "numpy",
        "scipy",
        "ortools",
        "pysat",
        "math",
        "itertools",
        "collections",
        "functools",
        "fractions",
        "heapq",
        "typing",
        "dataclasses",
        "enum",
        "numbers",
        "decimal",
        "bisect",
        "copy",
        "statistics",
        "operator",
        "re",
        "time",
        "warnings",
        "json",
        "random",
        "typing_extensions",
    }
)
DISALLOWED_BUILTINS = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "setattr",
        "delattr",
        "breakpoint",
        "input",
    }
)
DISALLOWED_DUNDERS = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__code__",
        "__closure__",
        "__class__",
        "__bases__",
        "__mro__",
        "__import__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
    }
)
HARNESS = r"""
import json, os, resource, signal, sys, traceback
def _main():
    job = json.loads(sys.stdin.read())
    code = job["code"]
    instances = job["instances"]
    timeout = job["timeout"]
    marker = job["marker"]
    sys.path.extend(job["package_paths"])
    resource.setrlimit(resource.RLIMIT_AS, (job["memory_limit"],) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (job["output_limit"],) * 2)
    del job
    out_stream = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    def report(entry):
        out_stream.write("\n" + marker + json.dumps(entry) + "\n")
        out_stream.flush()
    fired = False
    def _timeout(signum, frame):
        nonlocal fired
        fired = True
        raise TimeoutError("instance time limit")
    signal.signal(signal.SIGALRM, _timeout)
    try:
        scope = {"__name__": "candidate"}
        exec(compile(code, "candidate.py", "exec"), scope)
        solve = scope["solve"]
    except BaseException:
        report({"load_error": "load: " + traceback.format_exc(limit=3)[-1500:]})
        sys.exit(0)
    for data in instances:
        fired = False
        signal.alarm(timeout)
        try:
            out = solve(data)
            entry = {"ok": json.loads(json.dumps(out, default=lambda value: value.tolist()))}
        except BaseException:
            entry = {"error": traceback.format_exc(limit=3)[-1500:]}
        finally:
            signal.alarm(0)
        report({"timeout": True} if fired else entry)
_main()
"""


@dataclass(frozen=True)
class Verdict:
    outcome: str
    reason: str | None
    feedback: str | None = None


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


def _plain_getattr(name: ast.Name, parents: dict[ast.AST, ast.AST]) -> bool:
    call = parents.get(name)
    if not (isinstance(call, ast.Call) and call.func is name and len(call.args) >= 2):
        return False
    attribute = call.args[1]
    return (
        isinstance(attribute, ast.Constant)
        and isinstance(attribute.value, str)
        and not attribute.value.startswith("__")
    )


def unsafe_code_reason(code: str) -> str | None:
    """Reject disallowed imports, dangerous builtins, or sandbox-escape dunders before executing candidate code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return "disallowed relative import"
            if node.module.split(".")[0] not in ALLOWED_IMPORTS:
                return f"disallowed import: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DISALLOWED_BUILTINS:
            return f"disallowed builtin call: {node.func.id}"
        elif isinstance(node, ast.Name) and node.id == "getattr" and not _plain_getattr(node, parents):
            return "disallowed getattr: only a direct call with a literal, non-dunder attribute name"
        elif isinstance(node, ast.Attribute) and node.attr in DISALLOWED_DUNDERS:
            return f"disallowed attribute access: {node.attr}"
        elif isinstance(node, ast.Name) and node.id in DISALLOWED_DUNDERS:
            return f"disallowed name: {node.id}"
    return None


def run_candidate(code: str, instances: list[dict], timeout_s: int = INSTANCE_TIMEOUT_S) -> CandidateRun:
    """Raw outputs of the instances the candidate finished, and why it stopped early if it did."""
    unsafe = unsafe_code_reason(code)
    if unsafe is not None:
        return CandidateRun([], f"{REJECTED}{unsafe}")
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


def whole_numbers(value: object) -> object:
    """The value with every float within INTEGRAL_TOLERANCE of an integer made that int, as a solver reports one."""
    if isinstance(value, float) and math.isfinite(value) and abs(value - round(value)) <= INTEGRAL_TOLERANCE:
        return int(round(value))
    if isinstance(value, list):
        return [whole_numbers(item) for item in value]
    if isinstance(value, dict):
        return {key: whole_numbers(item) for key, item in value.items()}
    return value


def _score_one(family: str, spec: Spec, instance: Instance, raw: dict, check_solution: bool) -> Verdict:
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
        return Verdict(
            FAILED,
            f"status {out['status']}, expected {expected.status}",
            f"your model returned status {out['status']}",
        )
    if expected.status == INFEASIBLE:
        return Verdict(PASSED, None)
    try:
        objective = float(out.get("objective"))
    except (TypeError, ValueError):
        return Verdict(FAILED, f"objective not a number: {out.get('objective')!r}")
    if not math.isfinite(objective) or not same_objective(objective, expected.objective):
        return Verdict(
            FAILED,
            f"objective {objective}, expected {expected.objective}",
            f"your model returned objective {objective}, which is not the optimum of the stated problem",
        )
    if not check_solution:
        return Verdict(PASSED, None)
    checked = CHECKERS[family](instance.data, spec, whole_numbers(out.get("solution")))
    if checked is None:
        return Verdict(FAILED, SOLUTION_CHECK_FAILED)
    if not same_objective(checked, expected.objective):
        return Verdict(FAILED, f"solution's objective {checked} does not match the reported one")
    return Verdict(PASSED, None)


def score_candidate(
    family: str,
    spec: Spec,
    instances: tuple[Instance, ...],
    code: str,
    timeout_s: int = INSTANCE_TIMEOUT_S,
    check_solution: bool = True,
) -> Verdict:
    """Failed if any finished instance fails; else unverified on a timeout; else passed under default solver settings.

    Without check_solution only status and objective are compared, for answers asked to return no solution. The
    feedback of a failure says what the code produced on the first failing instance, never the expected result.
    """
    run = run_candidate(code, [i.data for i in instances], timeout_s)
    verdicts = [_score_one(family, spec, i, r, check_solution) for i, r in zip(instances, run.results, strict=False)]
    failed = [v for v in verdicts if v.outcome == FAILED]
    if failed:
        first = next(i for i, v in zip(instances, verdicts, strict=False) if v.outcome == FAILED)
        shown = failed[0].feedback or failed[0].reason
        if len(instances) > 1:
            shown = f"on this instance {shown}: {json.dumps(first.data)[:FEEDBACK_DATA_CHARS]}"
        return Verdict(FAILED, f"{len(failed)}/{len(instances)} instances failed; first: {failed[0].reason}", shown)
    if run.error is not None:
        return Verdict(UNVERIFIED if run.error == WHOLE_RUN_TIMEOUT else FAILED, run.error[:1500])
    if any(v.outcome == UNVERIFIED for v in verdicts):
        return Verdict(UNVERIFIED, "timeout on some instance")
    return Verdict(PASSED, None)
