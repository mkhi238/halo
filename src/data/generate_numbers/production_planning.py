"""Random instance data for the production_planning family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

LEFTOVER_RATE = 0.2


PRODUCE_RATE = 0.35


DEMAND_BREAKABLE = ("min_lot", "max_setups", "end_stock")


COSTED = ("min_cost", "max_profit")


def active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def initial_of(data: dict, spec: Spec) -> list[int]:
    return data["initial_inventory"] if "initial_inventory" in spec.constraints else [0] * data["n_products"]


def breakable(spec: Spec) -> tuple[str, ...]:
    return ("end_stock",) if spec.objective == "max_profit" else DEMAND_BREAKABLE


def is_int_grid(value: object, rows: int, columns: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == rows
        and all(isinstance(row, list) and len(row) == columns for row in value)
        and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for row in value for v in row)
    )


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_products": 2, "n_periods": 3, "max_lot": 3, "max_capacity": 4}
    n_products = int(rng.integers(2, 5))
    return {
        "n_products": n_products,
        "n_periods": int(rng.integers(4, 9)),
        "max_lot": 10,
        "max_capacity": 10 * n_products,
    }


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_products, n_periods, max_lot = size["n_products"], size["n_periods"], size["max_lot"]
    produced = rng.random((n_products, n_periods)) < PRODUCE_RATE
    busiest = (int(rng.integers(0, n_products)), int(rng.integers(0, n_periods)))
    produced[busiest] = True
    planted = np.where(produced, rng.integers(1, max_lot + 1, (n_products, n_periods)), 0)
    planted[busiest] = max_lot
    for t in range(n_periods):
        while planted[:, t].sum() > size["max_capacity"]:
            planted[np.argmax(planted[:, t]), t] -= 1
    keeps = "end_stock" in spec.constraints
    initial = rng.integers(0, max_lot + 1, n_products) if "initial_inventory" in spec.constraints else None
    demand = np.zeros((n_products, n_periods), dtype=int)
    for p in range(n_products):
        arrivals = [0] * int(initial[p] if initial is not None else 0)
        arrivals += [t for t in range(n_periods) for _ in range(planted[p, t])]
        for t in arrivals:
            if not (keeps and rng.random() < LEFTOVER_RATE):
                demand[p, rng.integers(t, n_periods)] += 1
    stock = np.cumsum(planted - demand, axis=1) + (initial[:, None] if initial is not None else 0)
    data: dict = {
        "n_products": n_products,
        "n_periods": n_periods,
        "demand": demand.tolist(),
        "capacity": [int(min(size["max_capacity"], c + rng.integers(0, max_lot + 1))) for c in planted.sum(axis=0)],
    }
    if spec.objective in COSTED:
        data["unit_cost"] = rng.integers(1, 6, n_products).tolist()
        cheap_setups = rng.random() < 0.5
        data["setup_cost"] = rng.integers(*((1, 3) if cheap_setups else (20, 60)), n_products).tolist()
        data["holding_cost"] = rng.integers(*((3, 7) if cheap_setups else (1, 3)), n_products).tolist()
    if spec.objective == "max_profit":
        data["price"] = [c + int(rng.integers(3, 16)) for c in data["unit_cost"]]
    if "max_inventory" in spec.constraints:
        data["max_inventory"] = [int(stock[p].max() + (rng.random() < 0.3)) for p in range(n_products)]
    if "min_lot" in spec.constraints:
        data["min_lot"] = [
            int(max(1, (planted[p][produced[p]].min() if produced[p].any() else max_lot) - rng.integers(0, 2)))
            for p in range(n_products)
        ]
    if initial is not None:
        data["initial_inventory"] = initial.tolist()
    if "exclusive" in spec.constraints:
        apart = [
            [p, q] for p, q in itertools.combinations(range(n_products), 2) if not (produced[p] & produced[q]).any()
        ]
        data["exclusive"] = apart[: max(1, n_products // 2)]
    if "max_setups" in spec.constraints:
        data["max_setups"] = int(produced.sum(axis=0).max())
    if keeps:
        data["end_stock"] = [int(max(0, stock[p, -1] - rng.integers(0, 2))) for p in range(n_products)]
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        setups = {int(i) for i in np.flatnonzero(produced.ravel())}
        data["shared"] = sample_shared(rng, shared_kinds, n_products * n_periods, setups)
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in breakable(spec))


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n_products, n_periods = data["n_products"], data["n_periods"]
    initial = initial_of(data, spec)
    keep = data["end_stock"] if "end_stock" in spec.constraints else [0] * n_products
    needy = [p for p in range(n_products) if sum(data["demand"][p]) + keep[p] > initial[p]]
    mechanism = rng.choice([c for c in breakable(spec) if c in spec.constraints])
    if mechanism == "min_lot":
        data["min_lot"][int(rng.choice(needy))] = max(data["capacity"]) + 1
    elif mechanism == "max_setups":
        data["max_setups"] = (len(needy) - 1) // n_periods
    else:
        data["end_stock"][int(rng.integers(0, n_products))] = max(initial) + sum(data["capacity"]) + 1
