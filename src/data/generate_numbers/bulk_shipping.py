"""Random instance data for the bulk_shipping family: divisible flows and decimal numbers."""

import numpy as np

from src.data.generate_numbers.bounds import round_down
from src.data.generate_problem_framework.problem_types import Spec


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_sources": 2, "n_sinks": 3}
    return {"n_sources": int(rng.integers(2, 5)), "n_sinks": int(rng.integers(3, 6))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_sources, n_sinks = size["n_sources"], size["n_sinks"]
    planted = rng.integers(5, 200, (n_sources, n_sinks)) / 10
    data: dict = {
        "n_sources": n_sources,
        "n_sinks": n_sinks,
        "supply": [round(float(s) * (1 + rng.integers(0, 21) / 100), 2) for s in planted.sum(axis=1)],
        "demand": [round(float(d), 2) for d in planted.sum(axis=0)],
    }
    if spec.objective != "min_max_source_load":
        data["cost"] = (rng.integers(100, 1500, (n_sources, n_sinks)) / 100).tolist()
    if spec.objective == "max_profit":
        data["price"] = (rng.integers(600, 2200, n_sinks) / 100).tolist()
    if "route_capacity" in spec.constraints:
        data["route_capacity"] = [
            [round(float(x) * (1 + rng.integers(0, 41) / 100), 2) for x in row] for row in planted
        ]
    if "min_usage" in spec.constraints:
        data["min_usage"] = [round(float(s) * rng.integers(70, 100) / 100, 2) for s in planted.sum(axis=1)]
    if "source_share" in spec.constraints:
        share = (planted / planted.sum(axis=0)).max()
        data["max_source_share"] = min(1.0, round(float(share) + rng.integers(1, 8) / 100, 2))
    if "sink_ratio" in spec.constraints:
        s, a, b = int(rng.integers(0, n_sources)), *(int(i) for i in rng.choice(n_sinks, size=2, replace=False))
        data["ratios"] = [[s, a, b, round_down(float(planted[s, a] / planted[s, b]) * rng.integers(80, 100) / 100)]]
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return "min_usage" in spec.constraints or spec.objective != "max_profit"


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    if "min_usage" in spec.constraints:
        source = int(rng.integers(0, data["n_sources"]))
        data["min_usage"][source] = round(data["supply"][source] + 10, 2)
    else:
        data["demand"][0] = round(sum(data["supply"]) + 10, 2)
