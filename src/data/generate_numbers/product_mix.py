"""Random instance data for the product_mix family: divisible quantities and decimal numbers."""

import numpy as np

from src.data.generate_numbers.bounds import round_down
from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("min_production", "min_total")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_products": int(rng.integers(2, 4)), "n_resources": 2}
    return {"n_products": int(rng.integers(2, 7)), "n_resources": int(rng.integers(2, 5))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_products, n_resources = size["n_products"], size["n_resources"]
    planted = rng.integers(20, 400, n_products) / 10
    usage = rng.integers(5, 90, (n_resources, n_products)) / 10
    data: dict = {
        "n_products": n_products,
        "n_resources": n_resources,
        "usage": usage.tolist(),
        "capacity": [round(float(u) * (1 + rng.integers(0, 16) / 100), 2) for u in usage @ planted],
    }
    unit = (rng.integers(150, 2000, n_products) / 100).tolist()
    if spec.objective == "max_profit":
        data["profit"] = unit
    elif spec.objective == "min_cost":
        data["cost"] = unit
        data["revenue"] = (rng.integers(200, 3000, n_products) / 100).tolist()
        data["target_revenue"] = round(float(np.dot(data["revenue"], planted)) * 0.9, 2)
    total = float(planted.sum())
    if "demand_cap" in spec.constraints:
        data["max_demand"] = [round(float(x) * (1 + rng.integers(0, 26) / 100), 2) for x in planted]
    if "min_production" in spec.constraints:
        data["min_make"] = [round(float(x) * rng.integers(20, 90) / 100, 2) for x in planted]
    if "share_limit" in spec.constraints:
        data["max_share"] = [min(1.0, round(float(x) / total + rng.integers(2, 12) / 100, 2)) for x in planted]
    if "ratio" in spec.constraints:
        pairs = [rng.choice(n_products, size=2, replace=False) for _ in range(int(rng.integers(1, 3)))]
        data["ratios"] = [
            [int(p), int(q), round_down(float(planted[p] / planted[q]) * rng.integers(80, 100) / 100)]
            for p, q in pairs
        ]
    if "min_total" in spec.constraints:
        data["min_total"] = round(total * rng.integers(85, 100) / 100, 2)
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    largest = [
        min(c / u for c, u in zip(data["capacity"], column, strict=True))
        for column in zip(*data["usage"], strict=True)
    ]
    if rng.choice([c for c in BREAKABLE if c in spec.constraints]) == "min_production":
        data["min_make"][0] = round(largest[0] + 5, 2)
    else:
        data["min_total"] = round(sum(largest) + 5, 2)
