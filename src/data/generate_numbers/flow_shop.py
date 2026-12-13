"""Random instance data for the flow shop family: processing times and rules drawn around a planted job sequence."""

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("deadline", "precedence")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_jobs": int(rng.integers(3, 5)), "n_machines": int(rng.integers(2, 4))}
    return {"n_jobs": int(rng.integers(4, 7)), "n_machines": int(rng.integers(3, 5))}


def horizon(data: dict) -> int:
    """A big-M no start or completion can exceed: every operation run back to back after the last release."""
    return sum(map(sum, data["processing"])) + max(data.get("release", [0]))


def _schedule(processing: np.ndarray, sequence: list[int], release: np.ndarray, no_wait: bool) -> np.ndarray:
    """Start times of the permutation schedule that runs jobs in sequence as early as possible."""
    n_machines = processing.shape[1]
    start = np.zeros_like(processing)
    free = np.zeros(n_machines, dtype=int)
    for job in sequence:
        if no_wait:
            offset = np.concatenate(([0], np.cumsum(processing[job])[:-1]))
            begin = max(int(release[job]), *(int(free[m] - offset[m]) for m in range(n_machines)))
            start[job] = begin + offset
        else:
            clock = int(release[job])
            for m in range(n_machines):
                start[job, m] = clock = max(clock, int(free[m]))
                clock += processing[job, m]
        free = start[job] + processing[job]
    return start


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n, m = size["n_jobs"], size["n_machines"]
    processing = rng.integers(1, 10, (n, m))
    release = rng.integers(0, 8, n) if "release" in spec.constraints else np.zeros(n, dtype=int)
    sequence = [int(j) for j in rng.permutation(n)]
    start = _schedule(processing, sequence, release, "no_wait" in spec.constraints)
    completion = start[:, -1] + processing[:, -1]
    data: dict = {"n_jobs": n, "n_machines": m, "processing": processing.tolist()}
    if spec.objective == "min_total_tardiness":
        data["due"] = [max(int(c) - int(rng.integers(-5, 15)), 1) for c in completion]
    if "release" in spec.constraints:
        data["release"] = release.tolist()
    if "deadline" in spec.constraints:
        data["deadline"] = [int(c + rng.integers(0, 6)) for c in completion]
    if "precedence" in spec.constraints:
        pairs = [[sequence[a], sequence[b]] for a in range(n) for b in range(a + 1, n)]
        picked = rng.choice(len(pairs), size=int(rng.integers(1, min(3, len(pairs)) + 1)), replace=False)
        data["precedence"] = sorted(pairs[k] for k in picked)
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    if mechanism == "precedence":
        a, b = data["precedence"][0]
        data["precedence"] = sorted([*data["precedence"], [b, a]])
        return
    job = int(rng.integers(0, data["n_jobs"]))
    earliest = data.get("release", [0] * data["n_jobs"])[job]
    data["deadline"][job] = earliest + sum(data["processing"][job]) - 1
