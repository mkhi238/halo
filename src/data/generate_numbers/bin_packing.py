"""Random instance data for the bin_packing family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

OWN_CONSTRAINTS = ("conflicts", "together", "max_items_per_bin", "bin_capacity", "forbidden")


OPTIONAL_PACKING = "max_packed_value"


def item_pairs(rng: np.random.Generator, candidates: list[tuple[int, int]], count: int) -> list[list[int]]:
    picked = rng.choice(len(candidates), size=min(count, len(candidates)), replace=False) if candidates else []
    return sorted(list(candidates[int(k)]) for k in picked)


def loads_of(data: dict, placed: list[int]) -> list[int]:
    loads = [0] * data["n_bins"]
    for i, b in enumerate(placed):
        if b >= 0:
            loads[b] += data["size"][i]
    return loads


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        n_bins = int(rng.integers(3, 5))
        return {"n_bins": n_bins, "n_items": int(rng.integers(n_bins + 1, 7 if n_bins == 3 else 6))}
    n_bins = int(rng.integers(4, 7))
    return {"n_bins": n_bins, "n_items": int(rng.integers(10, 17))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_items, n_bins = size["n_items"], size["n_bins"]
    used = rng.choice(n_bins, size=int(rng.integers(2, n_bins + 1)), replace=False)
    order = rng.permutation(n_items)
    placed = [0] * n_items
    for k, i in enumerate(order):
        placed[int(i)] = int(used[k]) if k < len(used) else int(rng.choice(used))
    if spec.objective == OPTIONAL_PACKING:
        for i in rng.choice(n_items, size=int(rng.integers(1, n_items // 2 + 1)), replace=False):
            placed[int(i)] = -1
    sizes = rng.integers(1, 20, n_items)
    data: dict = {"n_items": n_items, "n_bins": n_bins, "size": sizes.tolist()}
    loads = loads_of(data, placed)
    capacity = max(loads) + int(rng.integers(0, 3))
    data["capacity"] = capacity if spec.objective == OPTIONAL_PACKING else min(capacity, int(sizes.sum()) - 1)
    if spec.objective == "min_cost":
        data["open_cost"] = rng.integers(5, 30, n_bins).tolist()
    if spec.objective == OPTIONAL_PACKING:
        data["value"] = rng.integers(1, 20, n_items).tolist()
    pairs = list(itertools.combinations(range(n_items), 2))
    if "conflicts" in spec.constraints:
        apart = [(i, j) for i, j in pairs if placed[i] == -1 or placed[i] != placed[j]]
        data["conflicts"] = item_pairs(rng, apart, max(1, n_items // 3))
    if "together" in spec.constraints:
        joined = [(i, j) for i, j in pairs if placed[i] == placed[j]]
        data["together"] = item_pairs(rng, joined, max(1, n_items // 4))
    if "max_items_per_bin" in spec.constraints:
        data["max_items_per_bin"] = max(placed.count(b) for b in range(n_bins)) + int(rng.integers(0, 2))
    if "bin_capacity" in spec.constraints:
        data["bin_capacity"] = [min(data["capacity"], load + int(rng.integers(0, 4))) for load in loads]
    if "forbidden" in spec.constraints:
        allowed = [(i, b) for i in range(n_items) for b in range(n_bins) if placed[i] != b]
        data["forbidden"] = item_pairs(rng, allowed, max(1, n_items // 2))
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        data["shared"] = sample_shared(rng, shared_kinds, n_bins, {b for b in placed if b >= 0})
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return spec.objective != OPTIONAL_PACKING and any(c in spec.constraints for c in OWN_CONSTRAINTS)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n_items, n_bins, sizes = data["n_items"], data["n_bins"], data["size"]
    mechanism = rng.choice([c for c in OWN_CONSTRAINTS if c in spec.constraints])
    if mechanism == "conflicts":
        clique = sorted(int(i) for i in rng.choice(n_items, size=n_bins + 1, replace=False))
        data["conflicts"] = [list(pair) for pair in itertools.combinations(clique, 2)]
    elif mechanism == "together":
        largest = sorted(range(n_items), key=lambda i: sizes[i], reverse=True)
        count = next(
            k for k, total in enumerate(itertools.accumulate(sizes[i] for i in largest), 1) if total > data["capacity"]
        )
        data["together"] = [sorted([largest[k], largest[k + 1]]) for k in range(count - 1)]
    elif mechanism == "max_items_per_bin":
        data["max_items_per_bin"] = (n_items - 1) // n_bins
    elif mechanism == "bin_capacity":
        data["bin_capacity"] = [min(c, max(sizes) - 1) for c in data["bin_capacity"]]
    else:
        item = int(rng.integers(0, n_items))
        pairs = {tuple(pair) for pair in data["forbidden"]} | {(item, b) for b in range(n_bins)}
        data["forbidden"] = sorted(list(pair) for pair in pairs)
