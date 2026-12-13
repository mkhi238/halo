"""Random instance data for the unit commitment family: generators, demand and rules drawn around a planted dispatch."""

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("reserve", "ramp")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_units": int(rng.integers(2, 4)), "n_periods": int(rng.integers(3, 5))}
    return {"n_units": int(rng.integers(3, 6)), "n_periods": int(rng.integers(4, 7))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n, horizon = size["n_units"], size["n_periods"]
    low = rng.integers(10, 41, n)
    high = low + rng.integers(20, 81, n)
    on = np.zeros((n, horizon), dtype=bool)
    for u in range(n):
        first = int(rng.integers(0, horizon))
        on[u, first : int(rng.integers(first + 1, horizon + 1))] = True
    base = int(rng.integers(0, n))
    on[base, :] = True
    output = np.where(on, rng.integers(low[:, None], high[:, None] + 1, (n, horizon)), 0)
    needed = on & (rng.random((n, horizon)) < 0.5)
    needed[base, :] = True
    demand = (output * needed).sum(axis=0) - rng.integers(0, 10, horizon)
    data: dict = {
        "n_units": n,
        "n_periods": horizon,
        "min_output": low.tolist(),
        "max_output": high.tolist(),
        "demand": np.maximum(demand, 1).tolist(),
    }
    if spec.objective == "min_cost":
        data["fixed_cost"] = rng.integers(20, 101, n).tolist()
        data["unit_cost"] = rng.integers(1, 11, n).tolist()
        data["startup_cost"] = rng.integers(50, 401, n).tolist()
    capacity_on = (on * high[:, None]).sum(axis=0)
    if "reserve" in spec.constraints:
        data["reserve"] = [int(rng.integers(0, capacity_on[t] - data["demand"][t] + 1)) for t in range(horizon)]
    if "ramp" in spec.constraints:
        padded = np.concatenate([np.zeros((n, 1), dtype=int), output], axis=1)
        data["ramp"] = [int(np.abs(np.diff(padded[u])).max() + rng.integers(0, 6)) for u in range(n)]
    if "must_run" in spec.constraints:
        always = [u for u in range(n) if on[u].all()]
        data["must_run"] = sorted(int(u) for u in rng.choice(always, size=min(len(always), 2), replace=False))
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    if mechanism == "reserve":
        t = int(rng.integers(0, data["n_periods"]))
        data["reserve"][t] = sum(data["max_output"]) - data["demand"][t] + 1
    else:
        data["ramp"] = [low - 1 for low in data["min_output"]]
