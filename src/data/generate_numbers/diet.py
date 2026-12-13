"""Random instance data for the diet family: foods with nutrient contents and costs, rules drawn around a planted plan."""

import math

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("max_servings", "nutrient_cap", "total_servings")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_foods": int(rng.integers(3, 6)), "n_nutrients": int(rng.integers(2, 4))}
    return {"n_foods": int(rng.integers(5, 10)), "n_nutrients": int(rng.integers(3, 6))}


def serving_bound(data: dict, spec: Spec, food: int) -> int:
    """Servings of one food no optimal plan exceeds: the budget buys no more, and any more already meets every need."""
    bound = data["budget"] // data["cost"][food] if spec.objective == "max_nutrient" else max(data["requirement"])
    if "max_servings" in spec.constraints:
        bound = min(bound, data["max_servings"][food])
    return max(bound, 1)


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n, m = size["n_foods"], size["n_nutrients"]
    content = np.where(rng.random((n, m)) < 0.2, 0, rng.integers(1, 31, (n, m)))
    for f in np.flatnonzero(content.sum(axis=1) == 0):
        content[f, int(rng.integers(0, m))] = int(rng.integers(1, 31))
    cost = rng.integers(1, 16, n)
    plan = np.zeros(n, dtype=int)
    eaten = rng.choice(n, size=int(rng.integers(2, n)), replace=False)
    plan[eaten] = rng.integers(1, 7, len(eaten))
    totals = plan @ content
    share = (0.4, 0.9) if spec.objective == "max_nutrient" else (0.6, 1.0)
    data: dict = {
        "n_foods": n,
        "n_nutrients": m,
        "content": content.tolist(),
        "cost": cost.tolist(),
        "requirement": [math.ceil(t * rng.uniform(*share)) for t in totals],
    }
    if spec.objective == "max_nutrient":
        data["budget"] = int(plan @ cost) + int(rng.integers(0, 6))
    if "max_servings" in spec.constraints:
        data["max_servings"] = [int(p + rng.integers(0, 3)) for p in plan]
    if "nutrient_cap" in spec.constraints:
        data["nutrient_cap"] = [int(t + rng.integers(0, t // 3 + 2)) for t in totals]
    if "min_variety" in spec.constraints:
        data["min_variety"] = int(rng.integers(2, len(eaten) + 1))
    if "exclusive" in spec.constraints:
        pairs = [[a, b] for a in range(n) for b in range(a + 1, n) if not (plan[a] and plan[b])]
        picked = rng.choice(len(pairs), size=int(rng.integers(1, min(2, len(pairs)) + 1)), replace=False)
        data["exclusive"] = sorted(pairs[k] for k in picked)
    if "total_servings" in spec.constraints:
        data["serving_limit"] = int(plan.sum() + rng.integers(0, 3))
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    content, need = data["content"], data["requirement"]
    k = int(np.argmax(need))
    if mechanism == "nutrient_cap":
        data["nutrient_cap"][k] = need[k] - 1
    elif mechanism == "max_servings":
        data["max_servings"] = [
            (need[k] - 1) // (content[f][k] * data["n_foods"]) if content[f][k] else data["max_servings"][f]
            for f in range(data["n_foods"])
        ]
    else:
        richest = max(content[f][k] for f in range(data["n_foods"]))
        data["serving_limit"] = math.ceil(need[k] / richest) - 1
