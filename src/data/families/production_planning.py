"""Multi-period lot sizing: produce products over periods within a shared capacity, meeting demand from stock.

Solution format: {"produce": [[units of product p made in period t, for t] for p]}, plus "sell" of the same shape
for max_profit. Inventory follows from it: inventory[p][t] = inventory[p][t - 1] + produce[p][t] - outflow[p][t],
starting from initial_inventory[p] (0 without that constraint), where outflow is demand, or sell for max_profit.
Producing a product in a period (produce > 0) is a setup.
"""

import itertools
import math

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
BRUTE_FORCE_LIMIT = 10000
LEFTOVER_RATE = 0.2
PRODUCE_RATE = 0.35
OWN_CONSTRAINTS = ("max_inventory", "min_lot", "initial_inventory", "exclusive", "max_setups", "end_stock")
DEMAND_BREAKABLE = ("min_lot", "max_setups", "end_stock")
COSTED = ("min_cost", "max_profit")


def _active(data: dict, spec: Spec, key: str) -> list:
    return data[key] if key in spec.constraints else []


def _initial(data: dict, spec: Spec) -> list[int]:
    return data["initial_inventory"] if "initial_inventory" in spec.constraints else [0] * data["n_products"]


def _breakable(spec: Spec) -> tuple[str, ...]:
    return ("end_stock",) if spec.objective == "max_profit" else DEMAND_BREAKABLE


def _is_int_grid(value: object, rows: int, columns: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == rows
        and all(isinstance(row, list) and len(row) == columns for row in value)
        and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for row in value for v in row)
    )


def _earliest_sales(data: dict, spec: Spec, produce: list[list[int]]) -> list[list[int]]:
    """Sales made as early as possible, keeping end_stock: they maximize sales at every period, so they are optimal."""
    initial, sell = _initial(data, spec), []
    for p, row in enumerate(produce):
        keep = data["end_stock"][p] if "end_stock" in spec.constraints else 0
        left, stock, sales = max(0, initial[p] + sum(row) - keep), initial[p], []
        for t, made in enumerate(row):
            stock += made
            sold = min(data["demand"][p][t], stock, left)
            stock, left = stock - sold, left - sold
            sales.append(sold)
        sell.append(sales)
    return sell


class ProductionPlanningFamily(FamilyBase):
    name = "production_planning"
    objectives = ("min_cost", "max_profit", "min_peak_inventory", "min_setups")
    maximized = frozenset({"max_profit"})
    constraints = OWN_CONSTRAINTS + SHARED_CONSTRAINTS
    settings = (
        "a bakery planning bread and pastry batches over a week",
        "a brewery scheduling beer styles over months",
        "a steel mill rolling coil grades over shifts",
        "a pharmaceutical plant making tablet lines over weeks",
        "a furniture workshop building chairs and tables over weeks",
        "a print shop running book titles over days",
        "a chemical plant making product grades over campaigns",
        "a bottling line filling drink flavors over days",
        "a textile mill weaving fabric types over weeks",
        "an injection-molding shop making part families over shifts",
        "a dairy making cheeses and yogurts over days",
        "an electronics line assembling board models over weeks",
    )
    objective_text = {
        "min_cost": "Minimize the total cost: the sum over products p and periods t of unit_cost[p] * produce[p][t], plus setup_cost[p] if product p is produced in period t, plus holding_cost[p] * inventory[p][t].",
        "max_profit": "Maximize the profit: the sum over products p and periods t of price[p] * sell[p][t] minus unit_cost[p] * produce[p][t], minus setup_cost[p] if product p is produced in period t, minus holding_cost[p] * inventory[p][t]; sell[p][t] may be anything from 0 to demand[p][t].",
        "min_peak_inventory": "Minimize the largest total inventory over periods, where the total inventory of period t is the sum of inventory[p][t] over products p.",
        "min_setups": "Minimize the number of setups, a setup being a product p produced in a period t (produce[p][t] > 0).",
    }
    constraint_text = {
        "max_inventory": "inventory[p][t] must not exceed max_inventory[p] in any period t.",
        "min_lot": "In every period t, produce[p][t] must be either 0 or at least min_lot[p].",
        "initial_inventory": "Product p starts with initial_inventory[p] units in stock before period 0.",
        "exclusive": "For every pair [p, q] in exclusive, products p and q must not both be produced in the same period.",
        "max_setups": "At most max_setups products may be produced in any one period.",
        "end_stock": "inventory[p][n_periods - 1] must be at least end_stock[p].",
    }
    field_text = {
        "n_products": "n_products is the number of products, indexed 0 to n_products - 1.",
        "n_periods": "n_periods is the number of periods, indexed 0 to n_periods - 1.",
        "demand": "demand[p][t] is the number of units of product p demanded in period t; for every objective but max_profit it must be met in full from that period's production and stock, with no backlog. inventory[p][t], the stock of product p at the end of period t, is the stock at the end of period t - 1 (before period 0: initial_inventory[p], or 0 without it) plus produce[p][t] minus the units delivered in period t (demand[p][t], or sell[p][t] for max_profit), and must never be negative.",
        "capacity": "capacity[t] is the most units of all products together that can be produced in period t.",
        "unit_cost": "unit_cost[p] is the cost of producing one unit of product p.",
        "setup_cost": "setup_cost[p] is paid in every period in which product p is produced.",
        "holding_cost": "holding_cost[p] is paid per unit of product p held in stock at the end of each period.",
        "price": "price[p] is the revenue from selling one unit of product p.",
        "max_inventory": "max_inventory[p] is the most units of product p that may be held at the end of a period.",
        "min_lot": "min_lot[p] is the smallest positive production quantity of product p in a period.",
        "initial_inventory": "initial_inventory[p] is the stock of product p before period 0.",
        "exclusive": "exclusive is a list of product pairs [p, q].",
        "max_setups": "max_setups is the most products that may be produced in one period.",
        "end_stock": "end_stock[p] is the least stock of product p left at the end of the last period.",
    }
    choice_text = "choice index i stands for producing product i // n_periods in period i % n_periods (a setup)"
    solution_text = (
        'return the solution as {"produce": [[units of the product made in each period, for periods 0 to '
        'n_periods - 1], for products 0 to n_products - 1]}; for max_profit also include "sell" with the same '
        "shape, the units of each product sold in each period"
    )

    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        if tiny:
            return {"n_products": 2, "n_periods": 3, "max_lot": 3, "max_capacity": 4}
        n_products = int(rng.integers(2, 5))
        return {
            "n_products": n_products,
            "n_periods": int(rng.integers(4, 9)),
            "max_lot": 10,
            "max_capacity": 10 * n_products,
        }

    def sample(self, rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
        n_products, n_periods, max_lot = size["n_products"], size["n_periods"], size["max_lot"]
        produced = rng.random((n_products, n_periods)) < PRODUCE_RATE
        busiest = (int(rng.integers(0, n_products)), int(rng.integers(0, n_periods)))
        produced[busiest] = True
        planted = np.where(produced, rng.integers(1, max_lot + 1, (n_products, n_periods)), 0)
        planted[busiest] = max_lot
        for t in range(n_periods):
            while planted[:, t].sum() > size["max_capacity"]:
                planted[np.argmax(planted[:, t]), t] -= 1
        keeps = "end_stock" in spec.constraints
        initial = rng.integers(0, max_lot + 1, n_products) if "initial_inventory" in spec.constraints else None
        demand = np.zeros((n_products, n_periods), dtype=int)
        for p in range(n_products):
            arrivals = [0] * int(initial[p] if initial is not None else 0)
            arrivals += [t for t in range(n_periods) for _ in range(planted[p, t])]
            for t in arrivals:
                if not (keeps and rng.random() < LEFTOVER_RATE):
                    demand[p, rng.integers(t, n_periods)] += 1
        stock = np.cumsum(planted - demand, axis=1) + (initial[:, None] if initial is not None else 0)
        data: dict = {
            "n_products": n_products,
            "n_periods": n_periods,
            "demand": demand.tolist(),
            "capacity": [
                int(min(size["max_capacity"], c + rng.integers(0, max_lot + 1))) for c in planted.sum(axis=0)
            ],
        }
        if spec.objective in COSTED:
            data["unit_cost"] = rng.integers(1, 6, n_products).tolist()
            cheap_setups = rng.random() < 0.5
            data["setup_cost"] = rng.integers(*((1, 3) if cheap_setups else (20, 60)), n_products).tolist()
            data["holding_cost"] = rng.integers(*((3, 7) if cheap_setups else (1, 3)), n_products).tolist()
        if spec.objective == "max_profit":
            data["price"] = [c + int(rng.integers(3, 16)) for c in data["unit_cost"]]
        if "max_inventory" in spec.constraints:
            data["max_inventory"] = [int(stock[p].max() + (rng.random() < 0.3)) for p in range(n_products)]
        if "min_lot" in spec.constraints:
            data["min_lot"] = [
                int(max(1, (planted[p][produced[p]].min() if produced[p].any() else max_lot) - rng.integers(0, 2)))
                for p in range(n_products)
            ]
        if initial is not None:
            data["initial_inventory"] = initial.tolist()
        if "exclusive" in spec.constraints:
            apart = [
                [p, q]
                for p, q in itertools.combinations(range(n_products), 2)
                if not (produced[p] & produced[q]).any()
            ]
            data["exclusive"] = apart[: max(1, n_products // 2)]
        if "max_setups" in spec.constraints:
            data["max_setups"] = int(produced.sum(axis=0).max())
        if keeps:
            data["end_stock"] = [int(max(0, stock[p, -1] - rng.integers(0, 2))) for p in range(n_products)]
        shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
        if shared_kinds:
            setups = {int(i) for i in np.flatnonzero(produced.ravel())}
            data["shared"] = sample_shared(rng, shared_kinds, n_products * n_periods, setups)
        if not feasible:
            self._break(rng, data, spec)
        return data

    def supports_infeasible(self, spec: Spec) -> bool:
        return any(c in spec.constraints for c in _breakable(spec))

    def _break(self, rng: np.random.Generator, data: dict, spec: Spec) -> None:
        n_products, n_periods = data["n_products"], data["n_periods"]
        initial = _initial(data, spec)
        keep = data["end_stock"] if "end_stock" in spec.constraints else [0] * n_products
        needy = [p for p in range(n_products) if sum(data["demand"][p]) + keep[p] > initial[p]]
        mechanism = rng.choice([c for c in _breakable(spec) if c in spec.constraints])
        if mechanism == "min_lot":
            data["min_lot"][int(rng.choice(needy))] = max(data["capacity"]) + 1
        elif mechanism == "max_setups":
            data["max_setups"] = (len(needy) - 1) // n_periods
        else:
            data["end_stock"][int(rng.integers(0, n_products))] = max(initial) + sum(data["capacity"]) + 1

    def solve_milp(self, data: dict, spec: Spec) -> Result:
        n_products, n_periods = data["n_products"], data["n_periods"]
        n_cells = n_products * n_periods
        selling = spec.objective == "max_profit"
        n_vars = 3 * n_cells + (n_cells if selling else 0) + (1 if spec.objective == "min_peak_inventory" else 0)
        initial = _initial(data, spec)
        rows, lower_bounds, upper_bounds = [], [], []

        def add(coefficients: dict[int, float], low: float, high: float) -> None:
            row = np.zeros(n_vars)
            for i, v in coefficients.items():
                row[i] += v
            rows.append(row)
            lower_bounds.append(low)
            upper_bounds.append(high)

        def make(p: int, t: int) -> int:
            return p * n_periods + t

        def setup(p: int, t: int) -> int:
            return n_cells + make(p, t)

        def stock(p: int, t: int) -> int:
            return 2 * n_cells + make(p, t)

        def sell(p: int, t: int) -> int:
            return 3 * n_cells + make(p, t)

        cost = np.zeros(n_vars)
        upper = np.full(n_vars, np.inf)
        upper[n_cells : 2 * n_cells] = 1
        integrality = np.ones(n_vars)
        integrality[2 * n_cells : 3 * n_cells] = 0
        cells = list(itertools.product(range(n_products), range(n_periods)))
        if spec.objective in COSTED:
            for p, t in cells:
                cost[make(p, t)] = data["unit_cost"][p]
                cost[setup(p, t)] = data["setup_cost"][p]
                cost[stock(p, t)] = data["holding_cost"][p]
        if selling:
            for p, t in cells:
                cost[sell(p, t)] = -data["price"][p]
                upper[sell(p, t)] = data["demand"][p][t]
        if spec.objective == "min_setups":
            cost[n_cells : 2 * n_cells] = 1
        if spec.objective == "min_peak_inventory":
            cost[-1] = 1
            integrality[-1] = 0
            for t in range(n_periods):
                add({**{stock(p, t): 1 for p in range(n_products)}, n_vars - 1: -1}, -np.inf, 0)
        for p, t in cells:
            upper[make(p, t)] = data["capacity"][t]
            lot = data["min_lot"][p] if "min_lot" in spec.constraints else 1
            add({make(p, t): 1, setup(p, t): -data["capacity"][t]}, -np.inf, 0)
            add({make(p, t): 1, setup(p, t): -lot}, 0, np.inf)
            balance = {stock(p, t): 1, make(p, t): -1}
            if t > 0:
                balance[stock(p, t - 1)] = -1
            if selling:
                balance[sell(p, t)] = 1
            carried = initial[p] if t == 0 else 0
            known = carried - (0 if selling else data["demand"][p][t])
            add(balance, known, known)
            if "max_inventory" in spec.constraints:
                upper[stock(p, t)] = data["max_inventory"][p]
        for t in range(n_periods):
            add({make(p, t): 1 for p in range(n_products)}, -np.inf, data["capacity"][t])
            for p, q in _active(data, spec, "exclusive"):
                add({setup(p, t): 1, setup(q, t): 1}, -np.inf, 1)
            if "max_setups" in spec.constraints:
                add({setup(p, t): 1 for p in range(n_products)}, -np.inf, data["max_setups"])
        if "end_stock" in spec.constraints:
            for p in range(n_products):
                add({stock(p, n_periods - 1): 1}, data["end_stock"][p], np.inf)
        add_milp_rows(active_shared(data, spec.constraints), lambda i: n_cells + i, add)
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
            raise TimeoutError(f"production_planning MILP ended with status {result.status}: {result.message}")
        values = np.rint(result.x).astype(int)
        solution = {"produce": values[:n_cells].reshape(n_products, n_periods).tolist()}
        if selling:
            solution["sell"] = values[3 * n_cells : 4 * n_cells].reshape(n_products, n_periods).tolist()
        objective = -result.fun if spec.objective in self.maximized else result.fun
        return Result(OPTIMAL, int(round(objective)), solution)

    def solve_cp(self, data: dict, spec: Spec) -> Result:
        n_products, n_periods = data["n_products"], data["n_periods"]
        selling = spec.objective == "max_profit"
        initial = _initial(data, spec)
        model = cp_model.CpModel()
        make = [
            [model.NewIntVar(0, data["capacity"][t], f"make_{p}_{t}") for t in range(n_periods)]
            for p in range(n_products)
        ]
        setup = [[model.NewBoolVar(f"setup_{p}_{t}") for t in range(n_periods)] for p in range(n_products)]
        sell = [
            [model.NewIntVar(0, data["demand"][p][t], f"sell_{p}_{t}") for t in range(n_periods)]
            if selling
            else data["demand"][p]
            for p in range(n_products)
        ]
        stock = []
        for p in range(n_products):
            ceiling = (
                data["max_inventory"][p] if "max_inventory" in spec.constraints else initial[p] + sum(data["capacity"])
            )
            stock.append([model.NewIntVar(0, ceiling, f"stock_{p}_{t}") for t in range(n_periods)])
            lot = data["min_lot"][p] if "min_lot" in spec.constraints else 1
            for t in range(n_periods):
                model.Add(make[p][t] >= lot).OnlyEnforceIf(setup[p][t])
                model.Add(make[p][t] == 0).OnlyEnforceIf(setup[p][t].Not())
                before = stock[p][t - 1] if t > 0 else initial[p]
                model.Add(stock[p][t] == before + make[p][t] - sell[p][t])
        for t in range(n_periods):
            model.Add(sum(make[p][t] for p in range(n_products)) <= data["capacity"][t])
            for p, q in _active(data, spec, "exclusive"):
                model.AddBoolOr([setup[p][t].Not(), setup[q][t].Not()])
            if "max_setups" in spec.constraints:
                model.Add(sum(setup[p][t] for p in range(n_products)) <= data["max_setups"])
        if "end_stock" in spec.constraints:
            for p in range(n_products):
                model.Add(stock[p][-1] >= data["end_stock"][p])
        add_cp_constraints(
            model, active_shared(data, spec.constraints), lambda i: setup[i // n_periods][i % n_periods]
        )
        cells = list(itertools.product(range(n_products), range(n_periods)))
        if spec.objective in COSTED:
            spent = sum(
                data["unit_cost"][p] * make[p][t]
                + data["setup_cost"][p] * setup[p][t]
                + data["holding_cost"][p] * stock[p][t]
                for p, t in cells
            )
            if selling:
                model.Maximize(sum(data["price"][p] * sell[p][t] for p, t in cells) - spent)
            else:
                model.Minimize(spent)
        elif spec.objective == "min_setups":
            model.Minimize(sum(setup[p][t] for p, t in cells))
        else:
            totals = []
            for t in range(n_periods):
                total = model.NewIntVar(0, sum(initial) + n_products * sum(data["capacity"]), f"total_stock_{t}")
                model.Add(total == sum(stock[p][t] for p in range(n_products)))
                totals.append(total)
            peak = model.NewIntVar(0, sum(initial) + n_products * sum(data["capacity"]), "peak")
            model.AddMaxEquality(peak, totals)
            model.Minimize(peak)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
        solver.parameters.num_workers = 1
        status = solver.Solve(model)
        if status == cp_model.INFEASIBLE:
            return Result(INFEASIBLE, None, None)
        if status != cp_model.OPTIMAL:
            raise TimeoutError(f"production_planning CP ended with status {solver.StatusName(status)}")
        solution = {"produce": [[int(solver.Value(v)) for v in row] for row in make]}
        if selling:
            solution["sell"] = [[int(solver.Value(v)) for v in row] for row in sell]
        return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)

    def can_brute_force(self, data: dict) -> bool:
        plans = math.prod(math.comb(c + data["n_products"], data["n_products"]) for c in data["capacity"])
        return plans <= BRUTE_FORCE_LIMIT

    def solve_brute_force(self, data: dict, spec: Spec) -> Result:
        n_products, n_periods = data["n_products"], data["n_periods"]
        per_period = [
            [lots for lots in itertools.product(range(c + 1), repeat=n_products) if sum(lots) <= c]
            for c in data["capacity"]
        ]
        best = None
        for columns in itertools.product(*per_period):
            produce = [[columns[t][p] for t in range(n_periods)] for p in range(n_products)]
            solution = {"produce": produce}
            if spec.objective == "max_profit":
                solution["sell"] = _earliest_sales(data, spec, produce)
            objective = self.check(data, spec, solution)
            if objective is not None and (best is None or self.better(spec.objective, objective, best[0])):
                best = (objective, solution)
        if best is None:
            return Result(INFEASIBLE, None, None)
        return Result(OPTIMAL, best[0], best[1])

    def check(self, data: dict, spec: Spec, solution: dict) -> int | None:
        n_products, n_periods = data["n_products"], data["n_periods"]
        selling = spec.objective == "max_profit"
        if not isinstance(solution, dict) or not _is_int_grid(solution.get("produce"), n_products, n_periods):
            return None
        produce = solution["produce"]
        if selling:
            if not _is_int_grid(solution.get("sell"), n_products, n_periods):
                return None
            outflow = solution["sell"]
            if any(outflow[p][t] > data["demand"][p][t] for p in range(n_products) for t in range(n_periods)):
                return None
        else:
            outflow = data["demand"]
        if any(sum(produce[p][t] for p in range(n_products)) > data["capacity"][t] for t in range(n_periods)):
            return None
        initial, stock = _initial(data, spec), []
        for p in range(n_products):
            level, levels = initial[p], []
            for t in range(n_periods):
                level += produce[p][t] - outflow[p][t]
                levels.append(level)
            stock.append(levels)
        if any(level < 0 for row in stock for level in row):
            return None
        setups = {p * n_periods + t for p in range(n_products) for t in range(n_periods) if produce[p][t] > 0}
        if "max_inventory" in spec.constraints and any(
            max(stock[p]) > data["max_inventory"][p] for p in range(n_products)
        ):
            return None
        if "min_lot" in spec.constraints and any(
            0 < produce[p][t] < data["min_lot"][p] for p in range(n_products) for t in range(n_periods)
        ):
            return None
        for p, q in _active(data, spec, "exclusive"):
            if any(produce[p][t] > 0 and produce[q][t] > 0 for t in range(n_periods)):
                return None
        if "max_setups" in spec.constraints and any(
            sum(produce[p][t] > 0 for p in range(n_products)) > data["max_setups"] for t in range(n_periods)
        ):
            return None
        if "end_stock" in spec.constraints and any(stock[p][-1] < data["end_stock"][p] for p in range(n_products)):
            return None
        if not holds(active_shared(data, spec.constraints), setups):
            return None
        if spec.objective == "min_setups":
            return len(setups)
        if spec.objective == "min_peak_inventory":
            return max(sum(stock[p][t] for p in range(n_products)) for t in range(n_periods))
        spent = sum(
            data["unit_cost"][p] * produce[p][t] + data["holding_cost"][p] * stock[p][t]
            for p in range(n_products)
            for t in range(n_periods)
        ) + sum(data["setup_cost"][i // n_periods] for i in setups)
        if selling:
            return sum(data["price"][p] * sum(outflow[p]) for p in range(n_products)) - spent
        return spent
