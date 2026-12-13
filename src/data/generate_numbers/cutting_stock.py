"""Random instance data for the cutting stock family: stock rolls, demanded pieces and rules drawn around a planted cut."""

import itertools

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("stock_limit",)


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_items": int(rng.integers(2, 4)), "n_stocks": int(rng.integers(1, 3))}
    return {"n_items": int(rng.integers(3, 5)), "n_stocks": int(rng.integers(1, 4))}


def roll_bound(data: dict) -> int:
    """Rolls of one stock type no optimal plan exceeds: every used roll holds at least one piece."""
    return sum(data["demand"])


def _planted(rng: np.random.Generator, data: dict) -> list[tuple[int, list[int]]]:
    """A random first-fit cut: (stock type, pieces of each item) for every roll it uses."""
    pieces = [i for i, d in enumerate(data["demand"]) for _ in range(d)]
    rng.shuffle(pieces)
    rolls: list[tuple[int, list[int]]] = []
    for item in pieces:
        size = data["length"][item]
        for stock, cuts in rolls:
            if sum(c * data["length"][i] for i, c in enumerate(cuts)) + size <= data["stock_length"][stock]:
                cuts[item] += 1
                break
        else:
            fitting = [s for s, cap in enumerate(data["stock_length"]) if cap >= size]
            cuts = [0] * len(data["demand"])
            cuts[item] = 1
            rolls.append((int(rng.choice(fitting)), cuts))
    return rolls


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n, m = size["n_items"], size["n_stocks"]
    stock_length = sorted(int(v) for v in rng.choice(np.arange(50, 121), size=m, replace=False))
    data: dict = {
        "n_items": n,
        "n_stocks": m,
        "stock_length": stock_length,
        "length": rng.integers(10, stock_length[-1] // 2 + 1, n).tolist(),
        "demand": rng.integers(1, 4, n).tolist(),
    }
    if spec.objective == "min_cost":
        data["stock_cost"] = [int(v * rng.uniform(0.8, 1.3)) for v in stock_length]
    rolls = _planted(rng, data)
    if "piece_limit" in spec.constraints:
        data["piece_limit"] = max(sum(cuts) for _, cuts in rolls)
    if "stock_limit" in spec.constraints:
        used = np.bincount([s for s, _ in rolls], minlength=m)
        data["stock_limit"] = [int(u + rng.integers(0, 2)) for u in used]
    if "incompatible" in spec.constraints:
        shared = {frozenset(p) for _, cuts in rolls for p in itertools.combinations(np.flatnonzero(cuts).tolist(), 2)}
        free = [[a, b] for a, b in itertools.combinations(range(n), 2) if frozenset((a, b)) not in shared]
        if free:
            picked = rng.choice(len(free), size=int(rng.integers(1, min(2, len(free)) + 1)), replace=False)
            data["incompatible"] = sorted(free[k] for k in picked)
        else:
            data["incompatible"] = []
    if "max_types" in spec.constraints:
        data["max_types"] = max(int(np.count_nonzero(cuts)) for _, cuts in rolls)
    if not feasible:
        _break(data)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(data: dict) -> None:
    needed = sum(d * size for d, size in zip(data["demand"], data["length"], strict=True))
    share = (needed - 1) // data["n_stocks"]
    data["stock_limit"] = [share // cap for cap in data["stock_length"]]
