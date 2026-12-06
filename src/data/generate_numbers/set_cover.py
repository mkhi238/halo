"""Random instance data for the set_cover family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

MEMBERSHIP_RATE = 0.3


COVER_BREAKABLE = ("multi_cover", "max_sets", "coverage_cap")


def requirement_of(data: dict, spec: Spec) -> list[int]:
    return data["requirement"] if "multi_cover" in spec.constraints else [1] * data["n_elements"]


def breakable(spec: Spec) -> tuple[str, ...]:
    return ("mandatory",) if spec.objective == "max_covered_weight" else COVER_BREAKABLE


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_elements": int(rng.integers(5, 11)), "n_sets": int(rng.integers(8, 13))}
    return {"n_elements": int(rng.integers(10, 21)), "n_sets": int(rng.integers(15, 26))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_elements, n_sets = size["n_elements"], size["n_sets"]
    need = rng.integers(1, 3, n_elements) if "multi_cover" in spec.constraints else np.ones(n_elements, dtype=int)
    pool = rng.choice(n_sets, size=int(rng.integers(2, n_sets)), replace=False)
    contains = rng.random((n_sets, n_elements)) < MEMBERSHIP_RATE
    for e in range(n_elements):
        contains[rng.choice(pool, size=need[e], replace=False), e] = True
    for s in np.flatnonzero(~contains.any(axis=1)):
        contains[s, rng.integers(0, n_elements)] = True
    planted = list(pool)
    for s in pool:
        rest = [r for r in planted if r != s]
        if (contains[rest].sum(axis=0) >= need).all():
            planted = rest
    if spec.objective == "max_covered_weight" and len(planted) > 1:
        planted = planted[: int(rng.integers(1, len(planted)))]
    planted = sorted(int(s) for s in planted)
    covered = contains[planted].sum(axis=0)
    data: dict = {
        "n_elements": n_elements,
        "n_sets": n_sets,
        "members": [np.flatnonzero(row).tolist() for row in contains],
    }
    if spec.objective in ("min_cost", "max_covered_weight"):
        data["cost"] = rng.integers(1, 30, n_sets).tolist()
    if spec.objective == "max_covered_weight":
        data["element_weight"] = rng.integers(1, 20, n_elements).tolist()
        spent = sum(data["cost"][s] for s in planted)
        data["cost_limit"] = spent + int(rng.integers(0, spent // 5 + 2))
    if "multi_cover" in spec.constraints:
        data["requirement"] = need.tolist()
    if "max_sets" in spec.constraints:
        data["max_sets"] = len(planted) + int(rng.integers(0, 2))
    if "mandatory" in spec.constraints:
        count = int(rng.integers(1, max(1, len(planted) // 2) + 1))
        data["mandatory"] = sorted(int(s) for s in rng.choice(planted, size=count, replace=False))
    if "coverage_cap" in spec.constraints:
        data["coverage_cap"] = [int(c + rng.integers(0, 2)) for c in covered]
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        data["shared"] = sample_shared(rng, shared_kinds, n_sets, set(planted))
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in breakable(spec))


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    mechanism = rng.choice([c for c in breakable(spec) if c in spec.constraints])
    element = int(rng.integers(0, data["n_elements"]))
    requirement = requirement_of(data, spec)
    if mechanism == "mandatory":
        dearest = sorted(range(data["n_sets"]), key=lambda s: data["cost"][s], reverse=True)
        prefix = itertools.accumulate(data["cost"][s] for s in dearest)
        count = next((k for k, total in enumerate(prefix, 1) if total > data["cost_limit"]), None)
        if count is None:
            data["cost_limit"] = sum(data["cost"]) - 1
            count = data["n_sets"]
        data["mandatory"] = sorted(dearest[:count])
    elif mechanism == "multi_cover":
        data["requirement"][element] = sum(element in m for m in data["members"]) + 1
    elif mechanism == "max_sets":
        data["max_sets"] = max(requirement) - 1
    else:
        data["coverage_cap"][element] = requirement[element] - 1
