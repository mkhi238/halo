"""Generalized assignment: give every task to one agent at minimum total cost, under optional constraints."""

import itertools

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp

from src.data.families.base import INFEASIBLE, OPTIMAL, FamilyBase, Result

TIME_LIMIT_SECONDS = 10.0
BRUTE_FORCE_LIMIT = 5000


def _pairs(rng: np.random.Generator, candidates: list[tuple[int, int]], count: int) -> list[list[int]]:
    if not candidates:
        return []
    picked = rng.choice(len(candidates), size=min(count, len(candidates)), replace=False)
    return [list(candidates[i]) for i in sorted(picked)]


def _active(data: dict, constraints: tuple[str, ...], key: str) -> list:
    return data[key] if key in constraints else []


class AssignmentFamily(FamilyBase):
    name = "assignment"
    constraints = ("capacity", "max_tasks", "conflicts", "together", "forbidden")

    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        if tiny:
            return {"n_agents": int(rng.integers(2, 4)), "n_tasks": int(rng.integers(4, 7))}
        return {"n_agents": int(rng.integers(3, 7)), "n_tasks": int(rng.integers(8, 17))}

    def sample(self, rng: np.random.Generator, constraints: tuple[str, ...], size: dict, feasible: bool) -> dict:
        n_agents, n_tasks = size["n_agents"], size["n_tasks"]
        planted = rng.integers(0, n_agents, n_tasks)
        data = {"n_agents": n_agents, "n_tasks": n_tasks, "cost": rng.integers(1, 50, (n_agents, n_tasks)).tolist()}
        if "capacity" in constraints:
            load = rng.integers(1, 20, (n_agents, n_tasks))
            used = [int(sum(load[a, t] for t in range(n_tasks) if planted[t] == a)) for a in range(n_agents)]
            data["load"] = load.tolist()
            data["capacity"] = [u + int(rng.integers(0, u // 4 + 2)) for u in used]
        if "max_tasks" in constraints:
            counts = np.bincount(planted, minlength=n_agents)
            data["max_tasks"] = [int(c + rng.integers(0, 2)) for c in counts]
        if "conflicts" in constraints:
            apart = [(i, j) for i, j in itertools.combinations(range(n_tasks), 2) if planted[i] != planted[j]]
            data["conflicts"] = _pairs(rng, apart, max(1, n_tasks // 3))
        if "together" in constraints:
            same = [(i, j) for i, j in itertools.combinations(range(n_tasks), 2) if planted[i] == planted[j]]
            data["together"] = _pairs(rng, same, max(1, n_tasks // 4))
        if "forbidden" in constraints:
            allowed_off = [(a, t) for a in range(n_agents) for t in range(n_tasks) if planted[t] != a]
            data["forbidden"] = _pairs(rng, allowed_off, max(1, n_agents * n_tasks // 5))
        if not feasible:
            self._break(rng, data, constraints)
        return data

    def supports_infeasible(self, constraints: tuple[str, ...]) -> bool:
        return any(c in constraints for c in ("capacity", "max_tasks", "forbidden"))

    def _break(self, rng: np.random.Generator, data: dict, constraints: tuple[str, ...]) -> None:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        mechanism = rng.choice([c for c in ("capacity", "max_tasks", "forbidden") if c in constraints])
        if mechanism == "capacity":
            least = sum(min(data["load"][a][t] for a in range(n_agents)) for t in range(n_tasks))
            data["capacity"] = [max(0, least // n_agents - 1)] * n_agents
        elif mechanism == "max_tasks":
            data["max_tasks"] = [(n_tasks - 1) // n_agents] * n_agents
        else:
            task = int(rng.integers(0, n_tasks))
            pairs = {tuple(p) for p in data["forbidden"]} | {(a, task) for a in range(n_agents)}
            data["forbidden"] = [list(p) for p in sorted(pairs)]

    def solve_milp(self, data: dict, constraints: tuple[str, ...]) -> Result:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        index = np.arange(n_agents * n_tasks).reshape(n_agents, n_tasks)
        upper = np.ones(n_agents * n_tasks)
        rows, lower_bounds, upper_bounds = [], [], []

        def add(coefficients: dict[int, float], low: float, high: float) -> None:
            row = np.zeros(n_agents * n_tasks)
            for i, v in coefficients.items():
                row[i] = v
            rows.append(row)
            lower_bounds.append(low)
            upper_bounds.append(high)

        for t in range(n_tasks):
            add({index[a, t]: 1 for a in range(n_agents)}, 1, 1)
        for a in range(n_agents):
            if "capacity" in constraints:
                add({index[a, t]: data["load"][a][t] for t in range(n_tasks)}, -np.inf, data["capacity"][a])
            if "max_tasks" in constraints:
                add({index[a, t]: 1 for t in range(n_tasks)}, -np.inf, data["max_tasks"][a])
            for i, j in _active(data, constraints, "conflicts"):
                add({index[a, i]: 1, index[a, j]: 1}, -np.inf, 1)
            for i, j in _active(data, constraints, "together"):
                add({index[a, i]: 1, index[a, j]: -1}, 0, 0)
        for a, t in _active(data, constraints, "forbidden"):
            upper[index[a, t]] = 0
        result = milp(
            np.asarray(data["cost"], dtype=float).ravel(),
            constraints=LinearConstraint(np.array(rows), lower_bounds, upper_bounds),
            integrality=np.ones(n_agents * n_tasks),
            bounds=Bounds(np.zeros(n_agents * n_tasks), upper),
            options={"time_limit": TIME_LIMIT_SECONDS},
        )
        if result.status == 2:
            return Result(INFEASIBLE, None, None)
        if result.status != 0:
            raise TimeoutError(f"assignment MILP ended with status {result.status}: {result.message}")
        x = np.rint(result.x).reshape(n_agents, n_tasks)
        return Result(OPTIMAL, int(round(result.fun)), {"assign": [int(a) for a in x.argmax(axis=0)]})

    def solve_cp(self, data: dict, constraints: tuple[str, ...]) -> Result:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        model = cp_model.CpModel()
        agent = [model.NewIntVar(0, n_agents - 1, f"agent_{t}") for t in range(n_tasks)]
        chosen = [[model.NewBoolVar(f"x_{a}_{t}") for t in range(n_tasks)] for a in range(n_agents)]
        for a in range(n_agents):
            for t in range(n_tasks):
                model.Add(agent[t] == a).OnlyEnforceIf(chosen[a][t])
                model.Add(agent[t] != a).OnlyEnforceIf(chosen[a][t].Not())
        task_cost = []
        for t in range(n_tasks):
            column = [data["cost"][a][t] for a in range(n_agents)]
            cost = model.NewIntVar(min(column), max(column), f"cost_{t}")
            model.AddElement(agent[t], column, cost)
            task_cost.append(cost)
        for a in range(n_agents):
            if "capacity" in constraints:
                model.Add(sum(data["load"][a][t] * chosen[a][t] for t in range(n_tasks)) <= data["capacity"][a])
            if "max_tasks" in constraints:
                model.Add(sum(chosen[a]) <= data["max_tasks"][a])
        for i, j in _active(data, constraints, "conflicts"):
            model.Add(agent[i] != agent[j])
        for i, j in _active(data, constraints, "together"):
            model.Add(agent[i] == agent[j])
        for a, t in _active(data, constraints, "forbidden"):
            model.Add(agent[t] != a)
        model.Minimize(sum(task_cost))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
        solver.parameters.num_workers = 1
        status = solver.Solve(model)
        if status == cp_model.INFEASIBLE:
            return Result(INFEASIBLE, None, None)
        if status != cp_model.OPTIMAL:
            raise TimeoutError(f"assignment CP ended with status {solver.StatusName(status)}")
        objective = sum(solver.Value(c) for c in task_cost)
        return Result(OPTIMAL, int(objective), {"assign": [int(solver.Value(v)) for v in agent]})

    def can_brute_force(self, data: dict) -> bool:
        return data["n_agents"] ** data["n_tasks"] <= BRUTE_FORCE_LIMIT

    def solve_brute_force(self, data: dict, constraints: tuple[str, ...]) -> Result:
        best = None
        for assign in itertools.product(range(data["n_agents"]), repeat=data["n_tasks"]):
            objective = self.check(data, constraints, {"assign": list(assign)})
            if objective is not None and (best is None or objective < best[0]):
                best = (objective, list(assign))
        if best is None:
            return Result(INFEASIBLE, None, None)
        return Result(OPTIMAL, best[0], {"assign": best[1]})

    def check(self, data: dict, constraints: tuple[str, ...], solution: dict) -> int | None:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        assign = solution.get("assign") if isinstance(solution, dict) else None
        if not isinstance(assign, list) or len(assign) != n_tasks:
            return None
        if not all(isinstance(a, int) and not isinstance(a, bool) and 0 <= a < n_agents for a in assign):
            return None
        if "capacity" in constraints:
            for a in range(n_agents):
                if sum(data["load"][a][t] for t in range(n_tasks) if assign[t] == a) > data["capacity"][a]:
                    return None
        if "max_tasks" in constraints:
            for a in range(n_agents):
                if assign.count(a) > data["max_tasks"][a]:
                    return None
        if "conflicts" in constraints and any(assign[i] == assign[j] for i, j in data["conflicts"]):
            return None
        if "together" in constraints and any(assign[i] != assign[j] for i, j in data["together"]):
            return None
        if "forbidden" in constraints and any(assign[t] == a for a, t in data["forbidden"]):
            return None
        return sum(data["cost"][assign[t]][t] for t in range(n_tasks))
