"""Random instance data for the aircraft landing family: time windows and rules drawn around a planted landing schedule."""

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("separation", "precedence")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    return {"n_planes": int(rng.integers(3, 6)) if tiny else int(rng.integers(5, 10))}


def horizon(data: dict) -> int:
    """A big-M no gap between two landings can reach: the span of all windows plus the largest separation."""
    largest = max((max(row) for row in data.get("separation", [[0]])), default=0)
    return 2 * (max(data["latest"]) - min(data["earliest"])) + largest + 1


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n = size["n_planes"]
    order = list(range(n)) if "fixed_order" in spec.constraints else [int(p) for p in rng.permutation(n)]
    separation = rng.integers(2, 11, (n, n))
    np.fill_diagonal(separation, 0)
    landing = np.zeros(n, dtype=int)
    clock = int(rng.integers(0, 30))
    for plane in order:
        landing[plane] = clock
        clock += (10 if "separation" in spec.constraints else 1) + int(rng.integers(0, 15))
    earliest = np.maximum(landing - rng.integers(0, 31, n), 0)
    latest = landing + rng.integers(0, 31, n)
    target = np.array([int(rng.integers(earliest[p], latest[p] + 1)) for p in range(n)])
    data: dict = {
        "n_planes": n,
        "earliest": earliest.tolist(),
        "target": target.tolist(),
        "latest": latest.tolist(),
    }
    if spec.objective == "min_penalty":
        data["early_penalty"] = rng.integers(1, 21, n).tolist()
        data["late_penalty"] = rng.integers(1, 21, n).tolist()
    if "separation" in spec.constraints:
        data["separation"] = separation.tolist()
    if "precedence" in spec.constraints:
        pairs = [(order[a], order[b]) for a in range(n) for b in range(a + 1, n)]
        picked = rng.choice(len(pairs), size=int(rng.integers(1, min(3, len(pairs)) + 1)), replace=False)
        data["precedence"] = sorted([list(pairs[k]) for k in picked])
    if "max_late" in spec.constraints:
        data["max_late"] = int((landing > target).sum()) + int(rng.integers(0, 2))
    if "max_delay" in spec.constraints:
        data["max_delay"] = max(int((landing - target).max()), 0) + int(rng.integers(0, 4))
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
    a, b = (int(p) for p in rng.choice(data["n_planes"], size=2, replace=False))
    gap = min(data["separation"][a][b], data["separation"][b][a])
    start = data["earliest"][a]
    for plane in (a, b):
        data["earliest"][plane], data["latest"][plane] = start, start + gap - 1
        data["target"][plane] = start
