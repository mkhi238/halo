"""A problem's framework (objective and constraints), a solver result, a solved instance and a whole problem."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    objective: str
    constraints: tuple[str, ...]


@dataclass(frozen=True)
class Result:
    status: str
    objective: int | None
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
