"""A problem's framework (objective and constraints), a solver result, a solved instance and a whole problem."""

import math
from dataclasses import dataclass

OBJECTIVE_TOLERANCE = 1e-6


def same_objective(a: float | None, b: float | None) -> bool:
    """Whether two objective values are equal up to solver round-off."""
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=OBJECTIVE_TOLERANCE, abs_tol=OBJECTIVE_TOLERANCE)


@dataclass(frozen=True)
class Spec:
    objective: str
    constraints: tuple[str, ...]


@dataclass(frozen=True)
class Result:
    status: str
    objective: float | None
    solution: dict | None


@dataclass(frozen=True)
class Instance:
    data: dict
    result: Result


@dataclass(frozen=True)
class Problem:
    family: str
    spec: Spec
    instances: tuple[Instance, ...]
