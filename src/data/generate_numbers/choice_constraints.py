"""Parameters of the choice constraints (implies, excludes, either_or, at_most_k, at_least_k, budget)."""

import numpy as np

SHARED_CONSTRAINTS = ("implies", "excludes", "either_or", "at_most_k", "at_least_k", "budget")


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
