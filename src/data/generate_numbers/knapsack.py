"""Random instance data for the knapsack family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("mandatory", "min_items", "min_value")


TARGETED = ("min_weight", "min_max_usage")


def fractional_value_bound(value: list[int], weight: list[int], capacity: int) -> int:
    """Floor of the LP relaxation of the one-dimensional knapsack, an upper bound on any feasible value."""
    total, room = 0, capacity
    for i in sorted(range(len(value)), key=lambda i: value[i] / weight[i], reverse=True):
        if weight[i] <= room:
            total, room = total + value[i], room - weight[i]
        else:
            return total + room * value[i] // weight[i]
    return total


def breakable(spec: Spec) -> tuple[str, ...]:
    return BREAKABLE + ("max_items",) if spec.objective in TARGETED else BREAKABLE


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_items": int(rng.integers(8, 13)), "n_dims": int(rng.integers(2, 4))}
    return {"n_items": int(rng.integers(15, 31)), "n_dims": int(rng.integers(2, 5))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_items, n_dims = size["n_items"], size["n_dims"]
    planted = sorted(int(i) for i in rng.choice(n_items, size=int(rng.integers(1, n_items)), replace=False))
    weight = rng.integers(1, 20, (n_dims, n_items))
    value = np.maximum(1, weight.sum(axis=0) + rng.integers(-10, 11, n_items))
    used, total = weight[:, planted].sum(axis=1), weight.sum(axis=1)
    data: dict = {
        "n_items": n_items,
        "n_dims": n_dims,
        "value": value.tolist(),
        "weight": weight.tolist(),
        "capacity": [int(min(u + rng.integers(0, u // 4 + 2), t - 1)) for u, t in zip(used, total, strict=True)],
    }
    planted_value = int(value[planted].sum())
    if spec.objective in TARGETED:
        data["target_value"] = max(1, planted_value - int(rng.integers(0, planted_value // 3 + 1)))
    if "one_per_class" in spec.constraints:
        n_classes = len(planted) + int(rng.integers(0, 3))
        item_class = rng.integers(0, n_classes, n_items)
        item_class[planted] = rng.permutation(n_classes)[: len(planted)]
        data["item_class"] = item_class.tolist()
    if "mandatory" in spec.constraints:
        count = int(rng.integers(1, max(1, len(planted) // 2) + 1))
        data["mandatory"] = sorted(int(i) for i in rng.choice(planted, size=count, replace=False))
    if "min_items" in spec.constraints:
        data["min_items"] = max(0, len(planted) - int(rng.integers(0, 2)))
    if "max_items" in spec.constraints:
        data["max_items"] = len(planted) + int(rng.integers(0, 2))
    if "min_value" in spec.constraints:
        data["min_value"] = planted_value - int(rng.integers(0, planted_value // 5 + 2))
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        data["shared"] = sample_shared(rng, shared_kinds, n_items, set(planted))
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in breakable(spec))


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    weight, capacity = data["weight"][0], data["capacity"][0]
    mechanism = rng.choice([c for c in breakable(spec) if c in spec.constraints])
    if mechanism == "mandatory":
        heaviest = sorted(range(data["n_items"]), key=lambda i: weight[i], reverse=True)
        prefix = itertools.accumulate(weight[i] for i in heaviest)
        count = next(k for k, total in enumerate(prefix, 1) if total > capacity)
        data["mandatory"] = sorted(heaviest[:count])
    elif mechanism == "min_items":
        data["min_items"] = sum(1 for total in itertools.accumulate(sorted(weight)) if total <= capacity) + 1
    elif mechanism == "max_items":
        richest = itertools.accumulate(sorted(data["value"], reverse=True))
        data["max_items"] = sum(1 for total in richest if total < data["target_value"])
    else:
        data["min_value"] = fractional_value_bound(data["value"], weight, capacity) + 1
