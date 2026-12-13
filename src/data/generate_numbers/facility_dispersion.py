"""Random instance data for the facility dispersion family: site distances and rules drawn around a planted selection."""

import itertools

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("site_budget", "region_cap")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    return {"n_sites": int(rng.integers(4, 8)) if tiny else int(rng.integers(7, 13))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n = size["n_sites"]
    points = rng.integers(0, 101, (n, 2))
    distance = np.rint(np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))).astype(int)
    p = int(rng.integers(2, n // 2 + 2))
    chosen = sorted(int(s) for s in rng.choice(n, size=p, replace=False))
    data: dict = {"n_sites": n, "distance": distance.tolist(), "p": p}
    if "forbidden_pairs" in spec.constraints:
        pairs = [[a, b] for a, b in itertools.combinations(range(n), 2) if not (a in chosen and b in chosen)]
        picked = rng.choice(len(pairs), size=int(rng.integers(1, min(4, len(pairs)) + 1)), replace=False)
        data["forbidden_pairs"] = sorted(pairs[k] for k in picked)
    if "must_open" in spec.constraints:
        data["must_open"] = sorted(int(s) for s in rng.choice(chosen, size=int(rng.integers(1, 3)), replace=False))
    if "site_budget" in spec.constraints:
        data["cost"] = rng.integers(5, 51, n).tolist()
        data["budget"] = sum(data["cost"][s] for s in chosen) + int(rng.integers(0, 10))
    if "min_distance" in spec.constraints:
        data["min_distance"] = min(int(distance[a][b]) for a, b in itertools.combinations(chosen, 2))
    if "region_cap" in spec.constraints:
        n_regions = int(rng.integers(2, 4))
        data["region"] = rng.integers(0, n_regions, n).tolist()
        counts = np.bincount([data["region"][s] for s in chosen], minlength=n_regions)
        data["region_cap"] = int(counts.max())
    if not feasible:
        _break(data, spec, rng)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(data: dict, spec: Spec, rng: np.random.Generator) -> None:
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    if mechanism == "site_budget":
        data["budget"] = sum(sorted(data["cost"])[: data["p"]]) - 1
    else:
        n_regions = max(data["region"]) + 1
        data["region_cap"] = (data["p"] - 1) // n_regions
