"""Multi-dimensional knapsack: pick items within every capacity, under own and shared constraints, for one objective.

Solution format: {"take": [1 if item i is taken else 0, for items 0 to n_items - 1]}.
"""

import itertools

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp

from src.data.families.base import INFEASIBLE, OPTIMAL, FamilyBase, Result, Spec
from src.data.families.shared import (
    SHARED_CONSTRAINTS,
    active_shared,
    add_cp_constraints,
    add_milp_rows,
    holds,
    sample_shared,
)

TIME_LIMIT_SECONDS = 10.0
BRUTE_FORCE_LIMIT = 4096
OWN_CONSTRAINTS = ("one_per_class", "mandatory", "min_items", "max_items", "min_value")
BREAKABLE = ("mandatory", "min_items", "min_value")
TARGETED = ("min_weight", "min_max_usage")


def _fractional_value_bound(value: list[int], weight: list[int], capacity: int) -> int:
    """Floor of the LP relaxation of the one-dimensional knapsack, an upper bound on any feasible value."""
    total, room = 0, capacity
    for i in sorted(range(len(value)), key=lambda i: value[i] / weight[i], reverse=True):
        if weight[i] <= room:
            total, room = total + value[i], room - weight[i]
        else:
            return total + room * value[i] // weight[i]
    return total


def _breakable(spec: Spec) -> tuple[str, ...]:
    return BREAKABLE + ("max_items",) if spec.objective in TARGETED else BREAKABLE


class KnapsackFamily(FamilyBase):
    name = "knapsack"
    objectives = ("max_value", "min_weight", "max_items", "min_max_usage")
    maximized = frozenset({"max_value", "max_items"})
    constraints = OWN_CONSTRAINTS + SHARED_CONSTRAINTS
    settings = (
        "projects into an annual capital budget with money and staff limits",
        "cargo onto a plane with weight and volume limits",
        "ads into a broadcast break with airtime and audience caps",
        "experiments onto a satellite with power, mass and data limits",
        "items into a hiking pack with weight and volume limits",
        "jobs onto a server with CPU, memory and disk limits",
        "investments into a portfolio with cash and risk limits",
        "products onto a store shelf with width and depth limits",
        "features into a software release with developer and tester hours",
        "patients into a clinic day with doctor and nurse minutes",
        "containers onto a ship with weight and slot limits",
        "talks into a conference track with time and room-size limits",
    )
    objective_text = {
        "max_value": "Maximize the total value: the sum of value[i] over the taken items i.",
        "min_weight": "Minimize the sum of weight[0][i] over the taken items i, subject to the sum of value[i] over the taken items being at least target_value.",
        "max_items": "Maximize the number of taken items.",
        "min_max_usage": "Minimize the largest dimension usage, where the usage of dimension d is the sum of weight[d][i] over the taken items i, subject to the sum of value[i] over the taken items being at least target_value.",
    }
    constraint_text = {
        "one_per_class": "At most one item may be taken from each class, where item i belongs to class item_class[i].",
        "mandatory": "Every item listed in mandatory must be taken.",
        "min_items": "At least min_items items must be taken.",
        "max_items": "At most max_items items may be taken.",
        "min_value": "The sum of value[i] over the taken items must be at least min_value.",
    }
    field_text = {
        "n_items": "n_items is the number of items, indexed 0 to n_items - 1; each item is taken or not.",
        "n_dims": "n_dims is the number of capacity dimensions, indexed 0 to n_dims - 1.",
        "value": "value[i] is the value of item i.",
        "weight": "weight[d][i] is the amount of dimension d that item i uses.",
        "capacity": "capacity[d] is the most of dimension d the taken items may use in total; every dimension's limit always applies.",
        "target_value": "target_value is the least total value the taken items must reach.",
        "item_class": "item_class[i] is the class of item i.",
        "mandatory": "mandatory is a list of item indices.",
        "min_items": "min_items is the fewest items that may be taken.",
        "max_items": "max_items is the most items that may be taken.",
        "min_value": "min_value is the least total value the taken items must reach.",
    }
    choice_text = "choice index i stands for taking item i"
    solution_text = 'return the solution as {"take": [1 if the item is taken else 0, for items 0 to n_items - 1]}'

    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        if tiny:
            return {"n_items": int(rng.integers(8, 13)), "n_dims": int(rng.integers(2, 4))}
        return {"n_items": int(rng.integers(15, 31)), "n_dims": int(rng.integers(2, 5))}

    def sample(self, rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
        n_items, n_dims = size["n_items"], size["n_dims"]
        planted = sorted(int(i) for i in rng.choice(n_items, size=int(rng.integers(1, n_items)), replace=False))
        weight = rng.integers(1, 20, (n_dims, n_items))
        value = np.maximum(1, weight.sum(axis=0) + rng.integers(-10, 11, n_items))
        used, total = weight[:, planted].sum(axis=1), weight.sum(axis=1)
        data: dict = {
            "n_items": n_items,
            "n_dims": n_dims,
            "value": value.tolist(),
            "weight": weight.tolist(),
            "capacity": [int(min(u + rng.integers(0, u // 4 + 2), t - 1)) for u, t in zip(used, total, strict=True)],
        }
        planted_value = int(value[planted].sum())
        if spec.objective in TARGETED:
            data["target_value"] = max(1, planted_value - int(rng.integers(0, planted_value // 3 + 1)))
        if "one_per_class" in spec.constraints:
            n_classes = len(planted) + int(rng.integers(0, 3))
            item_class = rng.integers(0, n_classes, n_items)
            item_class[planted] = rng.permutation(n_classes)[: len(planted)]
            data["item_class"] = item_class.tolist()
        if "mandatory" in spec.constraints:
            count = int(rng.integers(1, max(1, len(planted) // 2) + 1))
            data["mandatory"] = sorted(int(i) for i in rng.choice(planted, size=count, replace=False))
        if "min_items" in spec.constraints:
            data["min_items"] = max(0, len(planted) - int(rng.integers(0, 2)))
        if "max_items" in spec.constraints:
            data["max_items"] = len(planted) + int(rng.integers(0, 2))
        if "min_value" in spec.constraints:
            data["min_value"] = planted_value - int(rng.integers(0, planted_value // 5 + 2))
        shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
        if shared_kinds:
            data["shared"] = sample_shared(rng, shared_kinds, n_items, set(planted))
        if not feasible:
            self._break(rng, data, spec)
        return data

    def supports_infeasible(self, spec: Spec) -> bool:
        return any(c in spec.constraints for c in _breakable(spec))

    def _break(self, rng: np.random.Generator, data: dict, spec: Spec) -> None:
        weight, capacity = data["weight"][0], data["capacity"][0]
        mechanism = rng.choice([c for c in _breakable(spec) if c in spec.constraints])
        if mechanism == "mandatory":
            heaviest = sorted(range(data["n_items"]), key=lambda i: weight[i], reverse=True)
            prefix = itertools.accumulate(weight[i] for i in heaviest)
            count = next(k for k, total in enumerate(prefix, 1) if total > capacity)
            data["mandatory"] = sorted(heaviest[:count])
        elif mechanism == "min_items":
            data["min_items"] = sum(1 for total in itertools.accumulate(sorted(weight)) if total <= capacity) + 1
        elif mechanism == "max_items":
            richest = itertools.accumulate(sorted(data["value"], reverse=True))
            data["max_items"] = sum(1 for total in richest if total < data["target_value"])
        else:
            data["min_value"] = _fractional_value_bound(data["value"], weight, capacity) + 1

    def solve_milp(self, data: dict, spec: Spec) -> Result:
        n_items, n_dims = data["n_items"], data["n_dims"]
        n_vars = n_items + (1 if spec.objective == "min_max_usage" else 0)
        rows, lower_bounds, upper_bounds = [], [], []

        def add(coefficients: dict[int, float], low: float, high: float) -> None:
            row = np.zeros(n_vars)
            for i, v in coefficients.items():
                row[i] += v
            rows.append(row)
            lower_bounds.append(low)
            upper_bounds.append(high)

        cost = np.zeros(n_vars)
        lower, upper = np.zeros(n_vars), np.ones(n_vars)
        integrality = np.ones(n_vars)
        every = range(n_items)
        if spec.objective == "max_value":
            cost[:n_items] = -np.asarray(data["value"], dtype=float)
        elif spec.objective == "min_weight":
            cost[:n_items] = data["weight"][0]
        elif spec.objective == "max_items":
            cost[:n_items] = -1
        else:
            cost[n_items] = 1
            upper[n_items] = np.inf
            integrality[n_items] = 0
            for d in range(n_dims):
                add({**{i: data["weight"][d][i] for i in every}, n_items: -1}, -np.inf, 0)
        if spec.objective in TARGETED:
            add({i: data["value"][i] for i in every}, data["target_value"], np.inf)
        for d in range(n_dims):
            add({i: data["weight"][d][i] for i in every}, -np.inf, data["capacity"][d])
        if "one_per_class" in spec.constraints:
            for c in set(data["item_class"]):
                add({i: 1 for i in every if data["item_class"][i] == c}, -np.inf, 1)
        if "mandatory" in spec.constraints:
            lower[data["mandatory"]] = 1
        if "min_items" in spec.constraints:
            add(dict.fromkeys(every, 1), data["min_items"], np.inf)
        if "max_items" in spec.constraints:
            add(dict.fromkeys(every, 1), -np.inf, data["max_items"])
        if "min_value" in spec.constraints:
            add({i: data["value"][i] for i in every}, data["min_value"], np.inf)
        add_milp_rows(active_shared(data, spec.constraints), lambda i: i, add)
        result = milp(
            cost,
            constraints=LinearConstraint(np.array(rows), lower_bounds, upper_bounds),
            integrality=integrality,
            bounds=Bounds(lower, upper),
            options={"time_limit": TIME_LIMIT_SECONDS},
        )
        if result.status == 2:
            return Result(INFEASIBLE, None, None)
        if result.status != 0:
            raise TimeoutError(f"knapsack MILP ended with status {result.status}: {result.message}")
        objective = -result.fun if spec.objective in self.maximized else result.fun
        return Result(OPTIMAL, int(round(objective)), {"take": [int(v) for v in np.rint(result.x[:n_items])]})

    def solve_cp(self, data: dict, spec: Spec) -> Result:
        n_items, n_dims = data["n_items"], data["n_dims"]
        model = cp_model.CpModel()
        take = [model.NewBoolVar(f"take_{i}") for i in range(n_items)]
        usage = [model.NewIntVar(0, data["capacity"][d], f"usage_{d}") for d in range(n_dims)]
        for d in range(n_dims):
            model.Add(usage[d] == sum(data["weight"][d][i] * take[i] for i in range(n_items)))
        total_value = sum(data["value"][i] * take[i] for i in range(n_items))
        if spec.objective == "max_value":
            model.Maximize(total_value)
        elif spec.objective == "min_weight":
            model.Minimize(usage[0])
        elif spec.objective == "max_items":
            model.Maximize(sum(take))
        else:
            peak = model.NewIntVar(0, max(data["capacity"]), "peak")
            model.AddMaxEquality(peak, usage)
            model.Minimize(peak)
        if spec.objective in TARGETED:
            model.Add(total_value >= data["target_value"])
        if "one_per_class" in spec.constraints:
            for c in set(data["item_class"]):
                model.AddAtMostOne(take[i] for i in range(n_items) if data["item_class"][i] == c)
        for i in data["mandatory"] if "mandatory" in spec.constraints else []:
            model.Add(take[i] == 1)
        if "min_items" in spec.constraints:
            model.Add(sum(take) >= data["min_items"])
        if "max_items" in spec.constraints:
            model.Add(sum(take) <= data["max_items"])
        if "min_value" in spec.constraints:
            model.Add(total_value >= data["min_value"])
        add_cp_constraints(model, active_shared(data, spec.constraints), lambda i: take[i])
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
        solver.parameters.num_workers = 1
        status = solver.Solve(model)
        if status == cp_model.INFEASIBLE:
            return Result(INFEASIBLE, None, None)
        if status != cp_model.OPTIMAL:
            raise TimeoutError(f"knapsack CP ended with status {solver.StatusName(status)}")
        return Result(OPTIMAL, int(round(solver.ObjectiveValue())), {"take": [int(solver.Value(v)) for v in take]})

    def can_brute_force(self, data: dict) -> bool:
        return 2 ** data["n_items"] <= BRUTE_FORCE_LIMIT

    def solve_brute_force(self, data: dict, spec: Spec) -> Result:
        best = None
        for take in itertools.product((0, 1), repeat=data["n_items"]):
            objective = self.check(data, spec, {"take": list(take)})
            if objective is not None and (best is None or self.better(spec.objective, objective, best[0])):
                best = (objective, list(take))
        if best is None:
            return Result(INFEASIBLE, None, None)
        return Result(OPTIMAL, best[0], {"take": best[1]})

    def check(self, data: dict, spec: Spec, solution: dict) -> int | None:
        n_items, n_dims = data["n_items"], data["n_dims"]
        take = solution.get("take") if isinstance(solution, dict) else None
        if not isinstance(take, list) or len(take) != n_items:
            return None
        if not all(isinstance(v, int) and not isinstance(v, bool) and v in (0, 1) for v in take):
            return None
        taken = {i for i in range(n_items) if take[i]}
        usage = [sum(data["weight"][d][i] for i in taken) for d in range(n_dims)]
        total_value = sum(data["value"][i] for i in taken)
        if any(usage[d] > data["capacity"][d] for d in range(n_dims)):
            return None
        if spec.objective in TARGETED and total_value < data["target_value"]:
            return None
        if "one_per_class" in spec.constraints:
            classes = [data["item_class"][i] for i in taken]
            if len(classes) != len(set(classes)):
                return None
        if "mandatory" in spec.constraints and not set(data["mandatory"]) <= taken:
            return None
        if "min_items" in spec.constraints and len(taken) < data["min_items"]:
            return None
        if "max_items" in spec.constraints and len(taken) > data["max_items"]:
            return None
        if "min_value" in spec.constraints and total_value < data["min_value"]:
            return None
        if not holds(active_shared(data, spec.constraints), taken):
            return None
        if spec.objective == "max_value":
            return total_value
        if spec.objective == "min_weight":
            return usage[0]
        if spec.objective == "max_items":
            return len(taken)
        return max(usage)
