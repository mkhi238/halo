"""Constraints any family with binary choices can take: logic between choices, counts over a group, a budget."""

from collections.abc import Callable

import numpy as np
from ortools.sat.python import cp_model

SHARED_CONSTRAINTS = ("implies", "excludes", "either_or", "at_most_k", "at_least_k", "budget")
SHARED_TEXT = {
    "implies": "For every pair [i, j] of choice indices in shared['implies'], if choice i is made then choice j must be made.",
    "excludes": "For every pair [i, j] of choice indices in shared['excludes'], choices i and j must not both be made.",
    "either_or": "For every pair [i, j] of choice indices in shared['either_or'], at least one of choices i and j must be made.",
    "at_most_k": "At most shared['at_most_k']['k'] of the choice indices listed in shared['at_most_k']['group'] may be made.",
    "at_least_k": "At least shared['at_least_k']['k'] of the choice indices listed in shared['at_least_k']['group'] must be made.",
    "budget": "The sum of shared['budget']['weight'][i] over the choice indices i that are made must not exceed shared['budget']['limit'].",
}
AddRow = Callable[[dict[int, float], float, float], None]


def _distinct_pair(rng: np.random.Generator, first: list[int], second: list[int]) -> list[int] | None:
    pairs = [(i, j) for i in first for j in second if i != j]
    return list(pairs[int(rng.integers(0, len(pairs)))]) if pairs else None


def _pairs(rng: np.random.Generator, count: int, draw) -> list[list[int]]:
    return [pair for pair in (draw() for _ in range(count)) if pair is not None]


def _group(rng: np.random.Generator, n_choices: int) -> list[int]:
    size = int(rng.integers(3, min(n_choices, 8) + 1))
    return sorted(int(i) for i in rng.choice(n_choices, size=size, replace=False))


def sample_shared(
    rng: np.random.Generator, kinds: tuple[str, ...], n_choices: int, planted: set[int]
) -> dict[str, object]:
    """Parameters of each shared constraint, all satisfied by the planted choice set."""
    chosen, unchosen, everything = sorted(planted), sorted(set(range(n_choices)) - planted), list(range(n_choices))
    count = max(1, n_choices // 10)
    out: dict[str, object] = {}
    for kind in kinds:
        if kind == "implies":
            out[kind] = _pairs(
                rng,
                count,
                lambda: (
                    _distinct_pair(rng, chosen, chosen)
                    if rng.random() < 0.5
                    else _distinct_pair(rng, unchosen, everything)
                ),
            )
        elif kind == "excludes":
            out[kind] = _pairs(rng, count, lambda: _distinct_pair(rng, chosen, unchosen))
        elif kind == "either_or":
            out[kind] = _pairs(rng, count, lambda: _distinct_pair(rng, chosen, everything))
        elif kind in ("at_most_k", "at_least_k"):
            group = _group(rng, n_choices)
            if kind == "at_least_k" and not set(group) & planted:
                group = sorted(set(group[1:]) | {int(rng.choice(chosen))})
            inside = len(set(group) & planted)
            k = inside + int(rng.integers(0, 2)) if kind == "at_most_k" else max(1, inside - int(rng.integers(0, 2)))
            out[kind] = {"group": group, "k": k}
        elif kind == "budget":
            weight = rng.integers(1, 30, n_choices)
            spent = int(sum(weight[i] for i in planted))
            out[kind] = {"weight": weight.tolist(), "limit": spent + int(rng.integers(0, spent // 5 + 2))}
        else:
            raise ValueError(f"unknown shared constraint {kind!r}")
    return out


def active_shared(data: dict, constraints: tuple[str, ...]) -> dict[str, object]:
    """The instance's shared-constraint parameters, limited to the constraints the spec keeps active."""
    return {kind: value for kind, value in data.get("shared", {}).items() if kind in constraints}


def add_milp_rows(shared: dict[str, object], var: Callable[[int], int], add: AddRow) -> None:
    """Linear rows for each shared constraint, over the MILP indices of the binary choices."""
    for i, j in shared.get("implies", []):
        add({var(i): 1, var(j): -1}, -np.inf, 0)
    for i, j in shared.get("excludes", []):
        add({var(i): 1, var(j): 1}, -np.inf, 1)
    for i, j in shared.get("either_or", []):
        add({var(i): 1, var(j): 1}, 1, np.inf)
    if "at_most_k" in shared:
        add({var(i): 1 for i in shared["at_most_k"]["group"]}, -np.inf, shared["at_most_k"]["k"])
    if "at_least_k" in shared:
        add({var(i): 1 for i in shared["at_least_k"]["group"]}, shared["at_least_k"]["k"], np.inf)
    if "budget" in shared:
        weight = shared["budget"]["weight"]
        add({var(i): weight[i] for i in range(len(weight))}, -np.inf, shared["budget"]["limit"])


def add_cp_constraints(
    model: cp_model.CpModel, shared: dict[str, object], choice: Callable[[int], cp_model.IntVar]
) -> None:
    """CP-SAT constraints for each shared constraint, over the Boolean choice variables."""
    for i, j in shared.get("implies", []):
        model.AddImplication(choice(i), choice(j))
    for i, j in shared.get("excludes", []):
        model.AddBoolOr([choice(i).Not(), choice(j).Not()])
    for i, j in shared.get("either_or", []):
        model.AddBoolOr([choice(i), choice(j)])
    if "at_most_k" in shared:
        model.Add(sum(choice(i) for i in shared["at_most_k"]["group"]) <= shared["at_most_k"]["k"])
    if "at_least_k" in shared:
        model.Add(sum(choice(i) for i in shared["at_least_k"]["group"]) >= shared["at_least_k"]["k"])
    if "budget" in shared:
        weight = shared["budget"]["weight"]
        model.Add(sum(weight[i] * choice(i) for i in range(len(weight))) <= shared["budget"]["limit"])


def holds(shared: dict[str, object], chosen: set[int]) -> bool:
    """Whether a set of chosen choices satisfies every shared constraint."""
    if any(i in chosen and j not in chosen for i, j in shared.get("implies", [])):
        return False
    if any(i in chosen and j in chosen for i, j in shared.get("excludes", [])):
        return False
    if any(i not in chosen and j not in chosen for i, j in shared.get("either_or", [])):
        return False
    if "at_most_k" in shared and len(chosen & set(shared["at_most_k"]["group"])) > shared["at_most_k"]["k"]:
        return False
    if "at_least_k" in shared and len(chosen & set(shared["at_least_k"]["group"])) < shared["at_least_k"]["k"]:
        return False
    if "budget" in shared:
        weight = shared["budget"]["weight"]
        if sum(weight[i] for i in chosen) > shared["budget"]["limit"]:
            return False
    return True
