"""Random instance data for the transportation family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

MAX_SOURCES_PLANTED = 3


OWN_CONSTRAINTS = ("route_capacity", "min_shipment", "max_sources", "forbidden", "min_usage")


def active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def breakable(spec: Spec) -> tuple[str, ...]:
    return ("min_usage",) if spec.objective == "max_profit" else OWN_CONSTRAINTS


def is_int_grid(value: object, rows: int, columns: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == rows
        and all(isinstance(row, list) and len(row) == columns for row in value)
        and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for row in value for v in row)
    )


def split(rng: np.random.Generator, total: int, parts: int) -> list[int]:
    cuts = sorted(int(c) for c in rng.choice(np.arange(1, total), size=parts - 1, replace=False))
    return [b - a for a, b in zip([0, *cuts], [*cuts, total], strict=True)]


def route_bound(data: dict, spec: Spec, s: int, c: int) -> int:
    bound = min(data["supply"][s], data["demand"][c])
    if "route_capacity" in spec.constraints:
        bound = min(bound, data["route_capacity"][s][c])
    if [s, c] in active(data, spec, "forbidden"):
        bound = 0
    return bound


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_suppliers": int(rng.integers(2, 4)), "n_customers": int(rng.integers(2, 4)), "max_demand": 2}
    return {"n_suppliers": int(rng.integers(3, 7)), "n_customers": int(rng.integers(4, 11)), "max_demand": 10}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_suppliers, n_customers = size["n_suppliers"], size["n_customers"]
    planted = np.zeros((n_suppliers, n_customers), dtype=int)
    for c in range(n_customers):
        total = int(rng.integers(1, size["max_demand"] + 1))
        parts = int(rng.integers(1, min(n_suppliers, total, MAX_SOURCES_PLANTED) + 1))
        sources = rng.choice(n_suppliers, size=parts, replace=False)
        planted[sources, c] = split(rng, total, parts)
    used = planted > 0
    received, sent = planted.sum(axis=0), planted.sum(axis=1)
    data: dict = {
        "n_suppliers": n_suppliers,
        "n_customers": n_customers,
        "supply": [int(max(1, v + rng.integers(0, 3))) for v in sent],
        "demand": received.tolist(),
        "cost": rng.integers(1, 21, (n_suppliers, n_customers)).tolist(),
    }
    if spec.objective == "min_cost_fixed_charge":
        data["fixed_cost"] = rng.integers(5, 41, (n_suppliers, n_customers)).tolist()
    if spec.objective == "max_profit":
        data["demand"] = [int(v + rng.integers(0, 2)) for v in received]
        data["price"] = [int(min(row) + rng.integers(1, 15)) for row in np.asarray(data["cost"]).T]
    if "route_capacity" in spec.constraints:
        data["route_capacity"] = (planted + rng.integers(0, 3, planted.shape)).tolist()
    if "min_shipment" in spec.constraints:
        data["min_shipment"] = int(max(1, planted[used].min() - rng.integers(0, 2)))
    if "max_sources" in spec.constraints:
        data["max_sources"] = [int(v + rng.integers(0, 2)) for v in used.sum(axis=0)]
    if "forbidden" in spec.constraints:
        idle = [[s, c] for s, c in itertools.product(range(n_suppliers), range(n_customers)) if not used[s, c]]
        count = min(len(idle), max(1, n_suppliers * n_customers // 4))
        picked = rng.choice(len(idle), size=count, replace=False) if idle else []
        data["forbidden"] = [idle[i] for i in sorted(picked)]
    if "min_usage" in spec.constraints:
        data["min_usage"] = [int(max(0, v - rng.integers(0, 3))) for v in sent]
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        routes = {int(i) for i in np.flatnonzero(used.ravel())}
        data["shared"] = sample_shared(rng, shared_kinds, n_suppliers * n_customers, routes)
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in breakable(spec))


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n_suppliers = data["n_suppliers"]
    mechanism = rng.choice([c for c in breakable(spec) if c in spec.constraints])
    customer = int(rng.integers(0, data["n_customers"]))
    if mechanism == "route_capacity":
        for s in range(n_suppliers):
            data["route_capacity"][s][customer] = 0
        data["route_capacity"][int(rng.integers(0, n_suppliers))][customer] = data["demand"][customer] - 1
    elif mechanism == "min_shipment":
        data["min_shipment"] = max(data["demand"]) + 1
    elif mechanism == "max_sources":
        data["max_sources"][customer] = 0
    elif mechanism == "forbidden":
        pairs = {tuple(p) for p in data["forbidden"]} | {(s, customer) for s in range(n_suppliers)}
        data["forbidden"] = [list(p) for p in sorted(pairs)]
    else:
        supplier = int(rng.integers(0, n_suppliers))
        data["min_usage"][supplier] = min(data["supply"][supplier], sum(data["demand"])) + 1
