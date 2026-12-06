"""Random instance data for the assignment family."""

import itertools

import numpy as np

from src.data.generate_numbers.choice_constraints import SHARED_CONSTRAINTS, sample_shared
from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("capacity", "max_tasks", "min_tasks", "forbidden")


def active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def pairs_of(rng: np.random.Generator, candidates: list[tuple[int, int]], count: int) -> list[list[int]]:
    if not candidates:
        return []
    picked = rng.choice(len(candidates), size=min(count, len(candidates)), replace=False)
    return [list(candidates[i]) for i in sorted(picked)]


def needs_load(spec: Spec) -> bool:
    return "capacity" in spec.constraints or spec.objective == "min_max_load"


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        return {"n_agents": int(rng.integers(2, 4)), "n_tasks": int(rng.integers(4, 7))}
    return {"n_agents": int(rng.integers(3, 7)), "n_tasks": int(rng.integers(8, 17))}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_agents, n_tasks = size["n_agents"], size["n_tasks"]
    planted = rng.integers(0, n_agents, n_tasks)
    counts = np.bincount(planted, minlength=n_agents)
    data: dict = {"n_agents": n_agents, "n_tasks": n_tasks}
    if spec.objective in ("min_cost", "min_cost_fixed"):
        data["cost"] = rng.integers(1, 50, (n_agents, n_tasks)).tolist()
    if spec.objective == "min_cost_fixed":
        data["fixed_cost"] = rng.integers(20, 100, n_agents).tolist()
    if spec.objective == "max_profit":
        data["profit"] = rng.integers(1, 50, (n_agents, n_tasks)).tolist()
    if needs_load(spec):
        data["load"] = rng.integers(1, 20, (n_agents, n_tasks)).tolist()
    if "capacity" in spec.constraints:
        used = [sum(data["load"][a][t] for t in range(n_tasks) if planted[t] == a) for a in range(n_agents)]
        data["capacity"] = [u + int(rng.integers(0, u // 4 + 2)) for u in used]
    if "max_tasks" in spec.constraints:
        data["max_tasks"] = [int(c + rng.integers(0, 2)) for c in counts]
    if "min_tasks" in spec.constraints:
        data["min_tasks"] = [int(max(0, c - rng.integers(0, 2))) for c in counts]
    if "conflicts" in spec.constraints:
        apart = [(i, j) for i, j in itertools.combinations(range(n_tasks), 2) if planted[i] != planted[j]]
        data["conflicts"] = pairs_of(rng, apart, max(1, n_tasks // 3))
    if "together" in spec.constraints:
        same = [(i, j) for i, j in itertools.combinations(range(n_tasks), 2) if planted[i] == planted[j]]
        data["together"] = pairs_of(rng, same, max(1, n_tasks // 4))
    if "forbidden" in spec.constraints:
        off = [(a, t) for a in range(n_agents) for t in range(n_tasks) if planted[t] != a]
        data["forbidden"] = pairs_of(rng, off, max(1, n_agents * n_tasks // 5))
    shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
    if shared_kinds:
        chosen = {int(planted[t]) * n_tasks + t for t in range(n_tasks)}
        data["shared"] = sample_shared(rng, shared_kinds, n_agents * n_tasks, chosen)
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    n_agents, n_tasks = data["n_agents"], data["n_tasks"]
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    if mechanism == "capacity":
        least = sum(min(data["load"][a][t] for a in range(n_agents)) for t in range(n_tasks))
        data["capacity"] = [max(0, least // n_agents - 1)] * n_agents
    elif mechanism == "max_tasks":
        data["max_tasks"] = [(n_tasks - 1) // n_agents] * n_agents
    elif mechanism == "min_tasks":
        data["min_tasks"] = [n_tasks // n_agents + 1] * n_agents
    else:
        task = int(rng.integers(0, n_tasks))
        pairs = {tuple(p) for p in data["forbidden"]} | {(a, task) for a in range(n_agents)}
        data["forbidden"] = [list(p) for p in sorted(pairs)]
