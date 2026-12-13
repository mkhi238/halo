"""Random instance data for the blending family: divisible amounts and decimal numbers."""

import numpy as np

from src.data.generate_numbers.bounds import round_down
from src.data.generate_problem_framework.problem_types import Spec


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_ingredients": 3, "n_qualities": 2}
    return {"n_ingredients": int(rng.integers(3, 8)), "n_qualities": int(rng.integers(2, 4))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_ingredients, n_qualities = size["n_ingredients"], size["n_qualities"]
    shares = rng.dirichlet(np.ones(n_ingredients))
    batch = float(rng.integers(50, 1000))
    planted = shares * batch
    content = rng.integers(10, 900, (n_ingredients, n_qualities)) / 10
    average = shares @ content
    cost = rng.integers(50, 2000, n_ingredients) / 100
    data: dict = {
        "n_ingredients": n_ingredients,
        "n_qualities": n_qualities,
        "batch": batch,
        "cost": cost.tolist(),
        "content": content.tolist(),
        "min_content": [round(float(a) * rng.integers(90, 100) / 100, 2) for a in average],
    }
    if spec.objective == "max_quality":
        data["budget"] = round(float(cost @ planted) * (1 + rng.integers(1, 16) / 100), 2)
    if "max_content" in spec.constraints:
        data["max_content"] = [round(float(a) * (1 + rng.integers(1, 11) / 100), 2) for a in average]
    if "availability" in spec.constraints:
        data["stock"] = [round(float(x) * (1 + rng.integers(1, 31) / 100) + 0.01, 2) for x in planted]
    if "max_share" in spec.constraints:
        data["max_share"] = [min(1.0, round(float(s) + rng.integers(2, 15) / 100, 2)) for s in shares]
    if "min_use" in spec.constraints:
        data["min_use"] = [round_down(float(x) * rng.integers(20, 90) / 100) for x in planted]
    if "ratio" in spec.constraints:
        pairs = [rng.choice(n_ingredients, size=2, replace=False) for _ in range(int(rng.integers(1, 3)))]
        data["ratios"] = [
            [int(i), int(j), round_down(float(planted[i] / planted[j]) * rng.integers(70, 96) / 100)] for i, j in pairs
        ]
    if not feasible:
        data["min_content"][int(rng.integers(0, n_qualities))] = round(float(content.max()) + 5, 2)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return True
