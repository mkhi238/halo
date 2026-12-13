"""Constraint rows of a reference MILP, grouped into rules by the source line that adds them, and the wrong version of
one rule a test instance must tell apart from the true model: the rule dropped, one of its rows dropped, its
inequalities made equalities, or its bounds moved by one."""

import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint

KINDS = ("drop", "drop_one", "tighten", "shift")


@dataclass(frozen=True)
class Mutation:
    rule: int
    kind: str
    which: int = 0


active_mutation: ContextVar[Mutation | None] = ContextVar("active_mutation", default=None)
rules_seen: ContextVar[Counter[int] | None] = ContextVar("rules_seen", default=None)


@contextmanager
def mutated(mutation: Mutation) -> Iterator[None]:
    token = active_mutation.set(mutation)
    try:
        yield
    finally:
        active_mutation.reset(token)


@contextmanager
def recording_rules() -> Iterator[Counter[int]]:
    """Counts, per rule, the rows every model built inside the block adds."""
    seen: Counter[int] = Counter()
    token = rules_seen.set(seen)
    try:
        yield seen
    finally:
        rules_seen.reset(token)


class Rows:
    def __init__(self, n_vars: int) -> None:
        self.n_vars = n_vars
        self.vectors: list[np.ndarray] = []
        self.lows: list[float] = []
        self.highs: list[float] = []
        self.counts: Counter[int] = Counter()

    def add(self, coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(self.n_vars)
        for index, value in coefficients.items():
            row[index] += value
        self._append(sys._getframe(1).f_lineno, row, low, high)

    def add_vector(self, row: np.ndarray, low: float, high: float) -> None:
        self._append(sys._getframe(1).f_lineno, np.asarray(row, dtype=float), low, high)

    def constraint(self) -> LinearConstraint | None:
        return LinearConstraint(np.array(self.vectors), self.lows, self.highs) if self.vectors else None

    def _append(self, rule: int, row: np.ndarray, low: float, high: float) -> None:
        position = self.counts[rule]
        self.counts[rule] += 1
        if (seen := rules_seen.get()) is not None:
            seen[rule] = max(seen[rule], self.counts[rule])
        mutation = active_mutation.get()
        if mutation is not None and mutation.rule == rule:
            if mutation.kind == "drop" or (mutation.kind == "drop_one" and mutation.which == position):
                return
            if mutation.kind == "tighten":
                low, high = (high, high) if np.isinf(low) else (low, low) if np.isinf(high) else (low, high)
            elif mutation.kind == "shift":
                low, high = low + 1, high + 1
        self.vectors.append(row)
        self.lows.append(low)
        self.highs.append(high)
