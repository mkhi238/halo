"""Random instance data for the facility_location family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

GRID_SIZE = 20


NEAREST_RATE = 0.7


P_OBJECTIVES = ("p_median", "p_center")


def active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def needs_demand(spec: Spec) -> bool:
    return spec.objective != "p_center" or "capacity" in spec.constraints


def breakable(spec: Spec) -> tuple[str, ...]:
    out = ["capacity", "max_distance", "forbidden"]
    if spec.objective in P_OBJECTIVES or "capacity" in spec.constraints:
        out.append("max_sites")
    if spec.objective != "min_total_cost":
        out.append("must_open")
    return tuple(out)


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_sites": int(rng.integers(3, 5)), "n_customers": int(rng.integers(4, 6))}
    return {"n_sites": int(rng.integers(5, 11)), "n_customers": int(rng.integers(10, 26))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_sites, n_customers = size["n_sites"], size["n_customers"]
    sites = rng.integers(0, GRID_SIZE + 1, (n_sites, 2))
    customers = rng.integers(0, GRID_SIZE + 1, (n_customers, 2))
    gaps = np.linalg.norm(sites[:, None, :] - customers[None, :, :], axis=2)
    distance = np.maximum(1, np.ceil(gaps)).astype(int)
    p = int(rng.integers(1, n_sites)) if spec.objective in P_OBJECTIVES else None
    count = p if p is not None else int(rng.integers(1, n_sites + 1))
    opened = sorted(int(s) for s in rng.choice(n_sites, size=count, replace=False))
    planted = [
        min(opened, key=lambda s: distance[s][c]) if rng.random() < NEAREST_RATE else int(rng.choice(opened))
        for c in range(n_customers)
    ]
    data: dict = {"n_sites": n_sites, "n_customers": n_customers, "distance": distance.tolist()}
    if needs_demand(spec):
        data["demand"] = rng.integers(1, 10, n_customers).tolist()
    if p is not None:
        data["p"] = p
    if spec.objective in ("min_total_cost", "max_covered_demand"):
        data["opening_cost"] = rng.integers(10, 60, n_sites).tolist()
    if spec.objective == "max_covered_demand":
        spent = sum(data["opening_cost"][s] for s in opened)
        data["opening_budget"] = spent + int(rng.integers(0, spent // 5 + 2))
        data["coverage_radius"] = int(np.median([distance[planted[c]][c] for c in range(n_customers)]))
    if "capacity" in spec.constraints:
        used = [sum(data["demand"][c] for c in range(n_customers) if planted[c] == s) for s in range(n_sites)]
        spare = sum(data["demand"]) // 2 + 1
        data["capacity"] = [
            u + int(rng.integers(0, u // 4 + 2)) if s in opened else int(rng.integers(0, spare))
            for s, u in enumerate(used)
        ]
    if "max_sites" in spec.constraints:
        data["max_sites"] = count + int(rng.integers(0, 2))
    if "max_distance" in spec.constraints:
        data["max_distance"] = int(max(distance[planted[c]][c] for c in range(n_customers))) + int(rng.integers(0, 2))
    if "forbidden" in spec.constraints:
        off = [(s, c) for s in range(n_sites) for c in range(n_customers) if planted[c] != s]
        picked = rng.choice(len(off), size=min(len(off), max(1, n_sites * n_customers // 5)), replace=False)
        data["forbidden"] = [list(off[i]) for i in sorted(picked)]
    if "must_open" in spec.constraints:
        chosen = int(rng.integers(1, max(1, count // 2) + 1))
        data["must_open"] = sorted(int(s) for s in rng.choice(opened, size=chosen, replace=False))
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        data["shared"] = sample_shared(rng, shared_kinds, n_sites, set(opened))
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in breakable(spec))


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n_sites, n_customers = data["n_sites"], data["n_customers"]
    mechanism = rng.choice([c for c in breakable(spec) if c in spec.constraints])
    customer = int(rng.integers(0, n_customers))
    if mechanism == "capacity":
        data["capacity"] = [(sum(data["demand"]) - 1) // n_sites] * n_sites
    elif mechanism == "max_distance":
        data["max_distance"] = min(data["distance"][s][customer] for s in range(n_sites)) - 1
    elif mechanism == "forbidden":
        pairs = {tuple(p) for p in data["forbidden"]} | {(s, customer) for s in range(n_sites)}
        data["forbidden"] = [list(p) for p in sorted(pairs)]
    elif mechanism == "max_sites":
        needed = data.get("p", 1)
        if "capacity" in spec.constraints:
            prefix = itertools.accumulate(sorted(data["capacity"], reverse=True))
            needed = max(needed, next(k for k, total in enumerate(prefix, 1) if total >= sum(data["demand"])))
        data["max_sites"] = needed - 1
    elif spec.objective in P_OBJECTIVES:
        data["must_open"] = sorted(int(s) for s in rng.choice(n_sites, size=data["p"] + 1, replace=False))
    else:
        dearest = sorted(range(n_sites), key=lambda s: data["opening_cost"][s], reverse=True)
        prefix = itertools.accumulate(data["opening_cost"][s] for s in dearest)
        count = next((k for k, total in enumerate(prefix, 1) if total > data["opening_budget"]), None)
        if count is None:
            data["opening_budget"] = sum(data["opening_cost"]) - 1
            count = n_sites
        data["must_open"] = sorted(dearest[:count])
