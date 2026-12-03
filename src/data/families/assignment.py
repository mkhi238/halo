"""Generalized assignment: give every task to one agent, under own and shared constraints, for one objective."""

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
BRUTE_FORCE_LIMIT = 5000
OWN_CONSTRAINTS = ("capacity", "max_tasks", "min_tasks", "conflicts", "together", "forbidden")
BREAKABLE = ("capacity", "max_tasks", "min_tasks", "forbidden")


def _active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def _pairs(rng: np.random.Generator, candidates: list[tuple[int, int]], count: int) -> list[list[int]]:
    if not candidates:
        return []
    picked = rng.choice(len(candidates), size=min(count, len(candidates)), replace=False)
    return [list(candidates[i]) for i in sorted(picked)]


def _needs_load(spec: Spec) -> bool:
    return "capacity" in spec.constraints or spec.objective == "min_max_load"


class AssignmentFamily(FamilyBase):
    name = "assignment"
    objectives = ("min_cost", "max_profit", "min_max_load", "min_cost_fixed")
    maximized = frozenset({"max_profit"})
    constraints = OWN_CONSTRAINTS + SHARED_CONSTRAINTS
    settings = (
        "hospital nurses to ward shifts",
        "delivery trucks to customer orders",
        "cloud servers to batch jobs",
        "teaching assistants to course sections",
        "machines to production orders",
        "consultants to client projects",
        "warehouse pickers to order batches",
        "translators to documents",
        "maintenance crews to repair tickets",
        "referees to tournament matches",
        "research labs to grant proposals",
        "call-center agents to customer queues",
    )
    objective_text = {
        "min_cost": "Minimize the total cost: the sum of cost[a][t] over every task t and the agent a it is given to.",
        "max_profit": "Maximize the total profit: the sum of profit[a][t] over every task t and the agent a it is given to.",
        "min_max_load": "Minimize the largest agent load, where an agent's load is the sum of load[a][t] over the tasks t it receives.",
        "min_cost_fixed": "Minimize the sum of cost[a][t] over all assignments plus fixed_cost[a] for every agent a that receives at least one task.",
    }
    constraint_text = {
        "capacity": "The sum of load[a][t] over the tasks t given to agent a must not exceed capacity[a].",
        "max_tasks": "Agent a may receive at most max_tasks[a] tasks.",
        "min_tasks": "Agent a must receive at least min_tasks[a] tasks.",
        "conflicts": "For every pair [i, j] in conflicts, tasks i and j must go to different agents.",
        "together": "For every pair [i, j] in together, tasks i and j must go to the same agent.",
        "forbidden": "For every pair [a, t] in forbidden, task t must not be given to agent a.",
    }
    field_text = {
        "n_agents": "n_agents is the number of agents, indexed 0 to n_agents - 1.",
        "n_tasks": "n_tasks is the number of tasks, indexed 0 to n_tasks - 1; every task goes to exactly one agent.",
        "cost": "cost[a][t] is the cost of giving task t to agent a.",
        "profit": "profit[a][t] is the profit of giving task t to agent a.",
        "fixed_cost": "fixed_cost[a] is paid once if agent a receives any task.",
        "load": "load[a][t] is the load task t places on agent a.",
        "capacity": "capacity[a] is the most load agent a can take.",
        "max_tasks": "max_tasks[a] is the most tasks agent a can take.",
        "min_tasks": "min_tasks[a] is the fewest tasks agent a must take.",
        "conflicts": "conflicts is a list of task pairs [i, j].",
        "together": "together is a list of task pairs [i, j].",
        "forbidden": "forbidden is a list of [agent, task] pairs.",
    }
    choice_text = "choice index i stands for giving task i % n_tasks to agent i // n_tasks"
    solution_text = 'return the solution as {"assign": [the agent index given each task, for tasks 0 to n_tasks - 1]}'

    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        if tiny:
            return {"n_agents": int(rng.integers(2, 4)), "n_tasks": int(rng.integers(4, 7))}
        return {"n_agents": int(rng.integers(3, 7)), "n_tasks": int(rng.integers(8, 17))}

    def sample(self, rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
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
        if _needs_load(spec):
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
            data["conflicts"] = _pairs(rng, apart, max(1, n_tasks // 3))
        if "together" in spec.constraints:
            same = [(i, j) for i, j in itertools.combinations(range(n_tasks), 2) if planted[i] == planted[j]]
            data["together"] = _pairs(rng, same, max(1, n_tasks // 4))
        if "forbidden" in spec.constraints:
            off = [(a, t) for a in range(n_agents) for t in range(n_tasks) if planted[t] != a]
            data["forbidden"] = _pairs(rng, off, max(1, n_agents * n_tasks // 5))
        shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
        if shared_kinds:
            chosen = {int(planted[t]) * n_tasks + t for t in range(n_tasks)}
            data["shared"] = sample_shared(rng, shared_kinds, n_agents * n_tasks, chosen)
        if not feasible:
            self._break(rng, data, spec)
        return data

    def supports_infeasible(self, spec: Spec) -> bool:
        return any(c in spec.constraints for c in BREAKABLE)

    def _break(self, rng: np.random.Generator, data: dict, spec: Spec) -> None:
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

    def solve_milp(self, data: dict, spec: Spec) -> Result:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        n_x = n_agents * n_tasks
        extra = 1 if spec.objective == "min_max_load" else n_agents if spec.objective == "min_cost_fixed" else 0
        n_vars = n_x + extra
        rows, lower_bounds, upper_bounds = [], [], []

        def x(a: int, t: int) -> int:
            return a * n_tasks + t

        def add(coefficients: dict[int, float], low: float, high: float) -> None:
            row = np.zeros(n_vars)
            for i, v in coefficients.items():
                row[i] += v
            rows.append(row)
            lower_bounds.append(low)
            upper_bounds.append(high)

        cost = np.zeros(n_vars)
        upper = np.ones(n_vars)
        integrality = np.ones(n_vars)
        if spec.objective in ("min_cost", "min_cost_fixed"):
            cost[:n_x] = np.asarray(data["cost"], dtype=float).ravel()
        if spec.objective == "max_profit":
            cost[:n_x] = -np.asarray(data["profit"], dtype=float).ravel()
        if spec.objective == "min_max_load":
            cost[n_x] = 1
            upper[n_x] = np.inf
            integrality[n_x] = 0
            for a in range(n_agents):
                add({**{x(a, t): data["load"][a][t] for t in range(n_tasks)}, n_x: -1}, -np.inf, 0)
        if spec.objective == "min_cost_fixed":
            for a in range(n_agents):
                cost[n_x + a] = data["fixed_cost"][a]
                for t in range(n_tasks):
                    add({x(a, t): 1, n_x + a: -1}, -np.inf, 0)
        for t in range(n_tasks):
            add({x(a, t): 1 for a in range(n_agents)}, 1, 1)
        for a in range(n_agents):
            if "capacity" in spec.constraints:
                add({x(a, t): data["load"][a][t] for t in range(n_tasks)}, -np.inf, data["capacity"][a])
            if "max_tasks" in spec.constraints:
                add({x(a, t): 1 for t in range(n_tasks)}, -np.inf, data["max_tasks"][a])
            if "min_tasks" in spec.constraints:
                add({x(a, t): 1 for t in range(n_tasks)}, data["min_tasks"][a], np.inf)
            for i, j in _active(data, spec, "conflicts"):
                add({x(a, i): 1, x(a, j): 1}, -np.inf, 1)
            for i, j in _active(data, spec, "together"):
                add({x(a, i): 1, x(a, j): -1}, 0, 0)
        for a, t in _active(data, spec, "forbidden"):
            upper[x(a, t)] = 0
        add_milp_rows(active_shared(data, spec.constraints), lambda i: i, add)
        result = milp(
            cost,
            constraints=LinearConstraint(np.array(rows), lower_bounds, upper_bounds),
            integrality=integrality,
            bounds=Bounds(np.zeros(n_vars), upper),
            options={"time_limit": TIME_LIMIT_SECONDS},
        )
        if result.status == 2:
            return Result(INFEASIBLE, None, None)
        if result.status != 0:
            raise TimeoutError(f"assignment MILP ended with status {result.status}: {result.message}")
        assign = np.rint(result.x[:n_x]).reshape(n_agents, n_tasks).argmax(axis=0)
        objective = -result.fun if spec.objective in self.maximized else result.fun
        return Result(OPTIMAL, int(round(objective)), {"assign": [int(a) for a in assign]})

    def solve_cp(self, data: dict, spec: Spec) -> Result:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        model = cp_model.CpModel()
        agent = [model.NewIntVar(0, n_agents - 1, f"agent_{t}") for t in range(n_tasks)]
        chosen = [[model.NewBoolVar(f"x_{a}_{t}") for t in range(n_tasks)] for a in range(n_agents)]
        for a in range(n_agents):
            for t in range(n_tasks):
                model.Add(agent[t] == a).OnlyEnforceIf(chosen[a][t])
                model.Add(agent[t] != a).OnlyEnforceIf(chosen[a][t].Not())

        def per_task(matrix: list[list[int]], label: str) -> list[cp_model.IntVar]:
            out = []
            for t in range(n_tasks):
                column = [matrix[a][t] for a in range(n_agents)]
                value = model.NewIntVar(min(column), max(column), f"{label}_{t}")
                model.AddElement(agent[t], column, value)
                out.append(value)
            return out

        if spec.objective == "min_cost":
            model.Minimize(sum(per_task(data["cost"], "cost")))
        elif spec.objective == "max_profit":
            model.Maximize(sum(per_task(data["profit"], "profit")))
        elif spec.objective == "min_max_load":
            peak = model.NewIntVar(0, int(np.sum(data["load"])), "peak")
            for a in range(n_agents):
                model.Add(sum(data["load"][a][t] * chosen[a][t] for t in range(n_tasks)) <= peak)
            model.Minimize(peak)
        else:
            used = [model.NewBoolVar(f"used_{a}") for a in range(n_agents)]
            for a in range(n_agents):
                for t in range(n_tasks):
                    model.AddImplication(chosen[a][t], used[a])
            fixed = sum(data["fixed_cost"][a] * used[a] for a in range(n_agents))
            model.Minimize(sum(per_task(data["cost"], "cost")) + fixed)
        for a in range(n_agents):
            if "capacity" in spec.constraints:
                model.Add(sum(data["load"][a][t] * chosen[a][t] for t in range(n_tasks)) <= data["capacity"][a])
            if "max_tasks" in spec.constraints:
                model.Add(sum(chosen[a]) <= data["max_tasks"][a])
            if "min_tasks" in spec.constraints:
                model.Add(sum(chosen[a]) >= data["min_tasks"][a])
        for i, j in _active(data, spec, "conflicts"):
            model.Add(agent[i] != agent[j])
        for i, j in _active(data, spec, "together"):
            model.Add(agent[i] == agent[j])
        for a, t in _active(data, spec, "forbidden"):
            model.Add(agent[t] != a)
        add_cp_constraints(model, active_shared(data, spec.constraints), lambda i: chosen[i // n_tasks][i % n_tasks])
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
        solver.parameters.num_workers = 1
        status = solver.Solve(model)
        if status == cp_model.INFEASIBLE:
            return Result(INFEASIBLE, None, None)
        if status != cp_model.OPTIMAL:
            raise TimeoutError(f"assignment CP ended with status {solver.StatusName(status)}")
        return Result(OPTIMAL, int(round(solver.ObjectiveValue())), {"assign": [int(solver.Value(v)) for v in agent]})

    def can_brute_force(self, data: dict) -> bool:
        return data["n_agents"] ** data["n_tasks"] <= BRUTE_FORCE_LIMIT

    def solve_brute_force(self, data: dict, spec: Spec) -> Result:
        best = None
        for assign in itertools.product(range(data["n_agents"]), repeat=data["n_tasks"]):
            objective = self.check(data, spec, {"assign": list(assign)})
            if objective is not None and (best is None or self.better(spec.objective, objective, best[0])):
                best = (objective, list(assign))
        if best is None:
            return Result(INFEASIBLE, None, None)
        return Result(OPTIMAL, best[0], {"assign": best[1]})

    def check(self, data: dict, spec: Spec, solution: dict) -> int | None:
        n_agents, n_tasks = data["n_agents"], data["n_tasks"]
        assign = solution.get("assign") if isinstance(solution, dict) else None
        if not isinstance(assign, list) or len(assign) != n_tasks:
            return None
        if not all(isinstance(a, int) and not isinstance(a, bool) and 0 <= a < n_agents for a in assign):
            return None
        tasks_of = [[t for t in range(n_tasks) if assign[t] == a] for a in range(n_agents)]
        loads = [sum(data["load"][a][t] for t in tasks_of[a]) for a in range(n_agents)] if _needs_load(spec) else []
        if "capacity" in spec.constraints and any(loads[a] > data["capacity"][a] for a in range(n_agents)):
            return None
        if "max_tasks" in spec.constraints and any(len(tasks_of[a]) > data["max_tasks"][a] for a in range(n_agents)):
            return None
        if "min_tasks" in spec.constraints and any(len(tasks_of[a]) < data["min_tasks"][a] for a in range(n_agents)):
            return None
        if any(assign[i] == assign[j] for i, j in _active(data, spec, "conflicts")):
            return None
        if any(assign[i] != assign[j] for i, j in _active(data, spec, "together")):
            return None
        if any(assign[t] == a for a, t in _active(data, spec, "forbidden")):
            return None
        if not holds(active_shared(data, spec.constraints), {assign[t] * n_tasks + t for t in range(n_tasks)}):
            return None
        if spec.objective == "max_profit":
            return sum(data["profit"][assign[t]][t] for t in range(n_tasks))
        if spec.objective == "min_max_load":
            return max(loads)
        total = sum(data["cost"][assign[t]][t] for t in range(n_tasks))
        if spec.objective == "min_cost_fixed":
            total += sum(data["fixed_cost"][a] for a in range(n_agents) if tasks_of[a])
        return total
