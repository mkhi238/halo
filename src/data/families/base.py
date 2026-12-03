"""Abstract problem family (random data, two reference models, brute force, checker) and the problem types it yields."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

OPTIMAL = "optimal"
INFEASIBLE = "infeasible"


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


class FamilyBase(ABC):
    name: str
    objectives: tuple[str, ...]
    maximized: frozenset[str] = frozenset()
    constraints: tuple[str, ...]
    settings: tuple[str, ...]
    objective_text: dict[str, str]
    constraint_text: dict[str, str]
    field_text: dict[str, str]
    choice_text: str
    solution_text: str

    def better(self, objective: str, a: int, b: int) -> bool:
        """Whether objective value a beats b under the objective's sense."""
        return a > b if objective in self.maximized else a < b

    @abstractmethod
    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        """Instance dimensions; tiny sizes are small enough to brute force."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
        """Random instance data; feasible=True plants a valid solution, False builds a provably infeasible one."""

    @abstractmethod
    def supports_infeasible(self, spec: Spec) -> bool:
        """Whether an infeasible instance can be built for this spec."""

    @abstractmethod
    def solve_milp(self, data: dict, spec: Spec) -> Result:
        """Exact optimum from the MILP reference model."""

    @abstractmethod
    def solve_cp(self, data: dict, spec: Spec) -> Result:
        """Exact optimum from the CP reference model."""

    @abstractmethod
    def can_brute_force(self, data: dict) -> bool:
        """Whether the instance is small enough to enumerate."""

    @abstractmethod
    def solve_brute_force(self, data: dict, spec: Spec) -> Result:
        """Exact optimum by enumerating every candidate solution."""

    @abstractmethod
    def check(self, data: dict, spec: Spec, solution: dict) -> int | None:
        """Objective of a solution, or None if it is malformed or violates a constraint."""
