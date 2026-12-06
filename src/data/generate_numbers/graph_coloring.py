"""Random instance data for the graph_coloring family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

EDGE_RATE = 0.4


UNCOLORED_RATE = 0.25


UNCOLORED = -1


OWN_CONSTRAINTS = ("precolored", "forbidden", "color_capacity", "same_color", "separation")


def optional_of(spec: Spec) -> bool:
    return spec.objective == "max_colored_weight"


def active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def breakable(spec: Spec) -> tuple[str, ...]:
    return ("precolored",) if optional_of(spec) else OWN_CONSTRAINTS


def pairs_of(rng: np.random.Generator, candidates: list, count: int) -> list[list[int]]:
    if not candidates:
        return []
    picked = rng.choice(len(candidates), size=min(count, len(candidates)), replace=False)
    return [list(candidates[i]) for i in sorted(picked)]


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        n_colors = int(rng.integers(3, 5))
        return {"n_vertices": int(rng.integers(4, 7 if n_colors == 3 else 6)), "n_colors": n_colors}
    return {"n_vertices": int(rng.integers(10, 19)), "n_colors": int(rng.integers(4, 7))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_vertices, n_colors = size["n_vertices"], size["n_colors"]
    planted = rng.integers(0, n_colors, n_vertices)
    if optional_of(spec):
        planted[rng.random(n_vertices) < UNCOLORED_RATE] = UNCOLORED
    anchors = rng.choice(n_vertices, size=2, replace=False)
    planted[anchors] = rng.choice(n_colors, size=2, replace=False)
    colored = [v for v in range(n_vertices) if planted[v] != UNCOLORED]
    allowed = [
        (u, v)
        for u, v in itertools.combinations(range(n_vertices), 2)
        if planted[u] == UNCOLORED or planted[v] == UNCOLORED or planted[u] != planted[v]
    ]
    edges = [list(p) for p in allowed if rng.random() < EDGE_RATE] or [sorted(int(v) for v in anchors)]
    data: dict = {"n_vertices": n_vertices, "n_colors": n_colors, "edges": edges}
    if spec.objective == "min_cost":
        data["cost"] = rng.integers(1, 30, (n_vertices, n_colors)).tolist()
    if spec.objective == "max_colored_weight":
        data["weight"] = rng.integers(1, 20, n_vertices).tolist()
    if "precolored" in spec.constraints:
        count = min(len(colored), int(rng.integers(1, max(1, n_vertices // 4) + 1)))
        picked = sorted(int(v) for v in rng.choice(colored, size=count, replace=False))
        data["precolored"] = [[v, int(planted[v])] for v in picked]
    if "forbidden" in spec.constraints:
        off = [(v, c) for v in range(n_vertices) for c in range(n_colors) if planted[v] != c]
        data["forbidden"] = pairs_of(rng, off, max(1, n_vertices * n_colors // 5))
    if "color_capacity" in spec.constraints:
        counts = np.bincount(planted[planted != UNCOLORED], minlength=n_colors)
        data["color_capacity"] = [int(c + rng.integers(0, 2)) for c in counts]
    if "same_color" in spec.constraints:
        same = [(u, v) for u, v in itertools.combinations(colored, 2) if planted[u] == planted[v]]
        data["same_color"] = pairs_of(rng, same, max(1, n_vertices // 4))
    if "separation" in spec.constraints:
        apart = [(u, v) for u, v in itertools.combinations(colored, 2) if abs(planted[u] - planted[v]) >= 2]
        data["separation"] = [
            [u, v, int(rng.integers(2, abs(planted[u] - planted[v]) + 1))]
            for u, v in pairs_of(rng, apart, max(1, n_vertices // 4))
        ]
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        chosen = {int(planted[v]) * n_vertices + v for v in colored}
        data["shared"] = sample_shared(rng, shared_kinds, n_colors * n_vertices, chosen)
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in breakable(spec))


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n_vertices, n_colors = data["n_vertices"], data["n_colors"]
    mechanism = rng.choice([c for c in breakable(spec) if c in spec.constraints])
    u, v = data["edges"][int(rng.integers(0, len(data["edges"])))]
    if mechanism == "precolored":
        color = int(rng.integers(0, n_colors))
        kept = [p for p in data["precolored"] if p[0] not in (u, v)]
        data["precolored"] = sorted(kept + [[u, color], [v, color]])
    elif mechanism == "forbidden":
        pairs = {tuple(p) for p in data["forbidden"]} | {(u, c) for c in range(n_colors)}
        data["forbidden"] = [list(p) for p in sorted(pairs)]
    elif mechanism == "color_capacity":
        data["color_capacity"] = [(n_vertices - 1) // n_colors] * n_colors
    elif mechanism == "same_color":
        data["same_color"] = sorted(data["same_color"] + [[u, v]])
    else:
        data["separation"] = sorted(data["separation"] + [[u, v, n_colors]])
