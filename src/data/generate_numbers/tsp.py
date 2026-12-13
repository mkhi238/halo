"""Random instance data for the traveling salesman family: a cost matrix and rules drawn around a planted tour."""

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("forbidden", "precedence", "must_follow")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    return {"n_cities": int(rng.integers(4, 8)) if tiny else int(rng.integers(7, 13))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n = size["n_cities"]
    cost = rng.integers(5, 100, (n, n))
    if rng.random() < 0.5:
        cost = np.triu(cost, 1) + np.triu(cost, 1).T
    np.fill_diagonal(cost, 0)
    tour = [0, *(int(c) + 1 for c in rng.permutation(n - 1))]
    legs = {(tour[k], tour[(k + 1) % n]) for k in range(n)}
    data: dict = {"n_cities": n, "cost": cost.tolist()}
    if "forbidden" in spec.constraints:
        free = [(i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in legs]
        picked = rng.choice(len(free), size=int(rng.integers(1, max(2, len(free) // 3))), replace=False)
        data["forbidden"] = sorted([list(free[k]) for k in picked])
    if "precedence" in spec.constraints:
        pairs = [(tour[a], tour[b]) for a in range(1, n) for b in range(a + 1, n)]
        picked = rng.choice(len(pairs), size=int(rng.integers(1, min(3, len(pairs)) + 1)), replace=False)
        data["precedence"] = sorted([list(pairs[k]) for k in picked])
    if "must_follow" in spec.constraints:
        picked = rng.choice(n, size=int(rng.integers(1, 3)), replace=False)
        data["must_follow"] = sorted([[tour[k], tour[(k + 1) % n]] for k in picked])
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n = data["n_cities"]
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    city = int(rng.integers(0, n))
    if mechanism == "forbidden":
        cut = {*map(tuple, data["forbidden"]), *((city, j) for j in range(n) if j != city)}
        data["forbidden"] = [list(pair) for pair in sorted(cut)]
    elif mechanism == "precedence":
        a, b = data["precedence"][0]
        data["precedence"] = sorted([*data["precedence"], [b, a]])
    else:
        i, j = data["must_follow"][0]
        k = next(c for c in range(n) if c not in (i, j))
        data["must_follow"] = sorted([*data["must_follow"], [i, k]])
