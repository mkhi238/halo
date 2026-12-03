"""Abstract problem family (random data, two reference models, brute force, checker) and the problem types it yields."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

OPTIMAL = "optimal"
INFEASIBLE = "infeasible"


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
    constraints: tuple[str, ...]
    instances: tuple[Instance, ...]


class FamilyBase(ABC):
    name: str
    constraints: tuple[str, ...]

    @abstractmethod
    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        """Instance dimensions; tiny sizes are small enough to brute force."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, constraints: tuple[str, ...], size: dict, feasible: bool) -> dict:
        """Random instance data; feasible=True plants a valid solution, False builds a provably infeasible one."""

    @abstractmethod
    def supports_infeasible(self, constraints: tuple[str, ...]) -> bool:
        """Whether an infeasible instance can be built with these constraints active."""

    @abstractmethod
    def solve_milp(self, data: dict, constraints: tuple[str, ...]) -> Result:
        """Exact optimum from the MILP reference model."""

    @abstractmethod
    def solve_cp(self, data: dict, constraints: tuple[str, ...]) -> Result:
        """Exact optimum from the CP reference model."""

    @abstractmethod
    def can_brute_force(self, data: dict) -> bool:
        """Whether the instance is small enough to enumerate."""

    @abstractmethod
    def solve_brute_force(self, data: dict, constraints: tuple[str, ...]) -> Result:
        """Exact optimum by enumerating every candidate solution."""

    @abstractmethod
    def check(self, data: dict, constraints: tuple[str, ...], solution: dict) -> int | None:
        """Objective of a solution, or None if it is malformed or violates a constraint."""
