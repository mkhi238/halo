"""Exact optimum of an instance from each family's reference MILP model (HiGHS)."""

import itertools
from collections.abc import Callable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.data.generate_numbers import assignment as assignment_numbers
from src.data.generate_numbers import bin_packing as bin_packing_numbers
from src.data.generate_numbers import facility_location as facility_location_numbers
from src.data.generate_numbers import graph_coloring as graph_coloring_numbers
from src.data.generate_numbers import job_shop as job_shop_numbers
from src.data.generate_numbers import knapsack as knapsack_numbers
from src.data.generate_numbers import production_planning as production_planning_numbers
from src.data.generate_numbers import set_cover as set_cover_numbers
from src.data.generate_numbers import transportation as transportation_numbers
from src.data.generate_numbers.choice_constraints import active_shared
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

TIME_LIMIT_SECONDS = 10.0


AddRow = Callable[[dict[int, float], float, float], None]


def add_milp_rows(shared: dict[str, object], var: Callable[[int], int], add: AddRow) -> None:
    """Linear rows for each shared constraint, over the MILP indices of the binary choices."""
    for i, j in shared.get("implies", []):
        add({var(i): 1, var(j): -1}, -np.inf, 0)
    for i, j in shared.get("excludes", []):
        add({var(i): 1, var(j): 1}, -np.inf, 1)
    for i, j in shared.get("either_or", []):
        add({var(i): 1, var(j): 1}, 1, np.inf)
    if "at_most_k" in shared:
        add({var(i): 1 for i in shared["at_most_k"]["group"]}, -np.inf, shared["at_most_k"]["k"])
    if "at_least_k" in shared:
        add({var(i): 1 for i in shared["at_least_k"]["group"]}, shared["at_least_k"]["k"], np.inf)
    if "budget" in shared:
        weight = shared["budget"]["weight"]
        add({var(i): weight[i] for i in range(len(weight))}, -np.inf, shared["budget"]["limit"])


def solve_assignment(data: dict, spec: Spec) -> Result:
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
        for i, j in assignment_numbers.active(data, spec, "conflicts"):
            add({x(a, i): 1, x(a, j): 1}, -np.inf, 1)
        for i, j in assignment_numbers.active(data, spec, "together"):
            add({x(a, i): 1, x(a, j): -1}, 0, 0)
    for a, t in assignment_numbers.active(data, spec, "forbidden"):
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
    objective = -result.fun if spec.objective in FAMILIES["assignment"].maximized else result.fun
    return Result(OPTIMAL, int(round(objective)), {"assign": [int(a) for a in assign]})


def solve_production_planning(data: dict, spec: Spec) -> Result:
    n_products, n_periods = data["n_products"], data["n_periods"]
    n_cells = n_products * n_periods
    selling = spec.objective == "max_profit"
    n_vars = 3 * n_cells + (n_cells if selling else 0) + (1 if spec.objective == "min_peak_inventory" else 0)
    initial = production_planning_numbers.initial_of(data, spec)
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
    if spec.objective in production_planning_numbers.COSTED:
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
        for p, q in production_planning_numbers.active(data, spec, "exclusive"):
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
    objective = -result.fun if spec.objective in FAMILIES["production_planning"].maximized else result.fun
    return Result(OPTIMAL, int(round(objective)), solution)


def solve_knapsack(data: dict, spec: Spec) -> Result:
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
    if spec.objective in knapsack_numbers.TARGETED:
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
    objective = -result.fun if spec.objective in FAMILIES["knapsack"].maximized else result.fun
    return Result(OPTIMAL, int(round(objective)), {"take": [int(v) for v in np.rint(result.x[:n_items])]})


def solve_set_cover(data: dict, spec: Spec) -> Result:
    n_elements, n_sets = data["n_elements"], data["n_sets"]
    requirement = set_cover_numbers.requirement_of(data, spec)
    n_extra = (
        n_elements if spec.objective == "max_covered_weight" else 1 if spec.objective == "min_max_overload" else 0
    )
    n_vars = n_sets + n_extra
    rows, lower_bounds, upper_bounds = [], [], []

    def add(coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(n_vars)
        for i, v in coefficients.items():
            row[i] += v
        rows.append(row)
        lower_bounds.append(low)
        upper_bounds.append(high)

    def containing(e: int) -> dict[int, float]:
        return {s: 1 for s in range(n_sets) if e in data["members"][s]}

    cost = np.zeros(n_vars)
    lower, upper = np.zeros(n_vars), np.ones(n_vars)
    integrality = np.ones(n_vars)
    if spec.objective == "max_covered_weight":
        cost[n_sets:] = -np.asarray(data["element_weight"], dtype=float)
        add({s: data["cost"][s] for s in range(n_sets)}, -np.inf, data["cost_limit"])
        for e in range(n_elements):
            add({**dict.fromkeys(containing(e), -1), n_sets + e: requirement[e]}, -np.inf, 0)
    else:
        for e in range(n_elements):
            add(containing(e), requirement[e], np.inf)
    if spec.objective == "min_cost":
        cost[:n_sets] = data["cost"]
    elif spec.objective == "min_sets":
        cost[:n_sets] = 1
    elif spec.objective == "min_max_overload":
        cost[n_sets] = 1
        upper[n_sets] = np.inf
        integrality[n_sets] = 0
        for e in range(n_elements):
            add({**containing(e), n_sets: -1}, -np.inf, requirement[e])
    if "max_sets" in spec.constraints:
        add(dict.fromkeys(range(n_sets), 1), -np.inf, data["max_sets"])
    if "mandatory" in spec.constraints:
        lower[data["mandatory"]] = 1
    if "coverage_cap" in spec.constraints:
        for e in range(n_elements):
            add(containing(e), -np.inf, data["coverage_cap"][e])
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
        raise TimeoutError(f"set_cover MILP ended with status {result.status}: {result.message}")
    objective = -result.fun if spec.objective in FAMILIES["set_cover"].maximized else result.fun
    return Result(OPTIMAL, int(round(objective)), {"chosen": [int(v) for v in np.rint(result.x[:n_sets])]})


def solve_job_shop(data: dict, spec: Spec) -> Result:
    n_jobs, horizon = data["n_jobs"], data["horizon"]
    ops = job_shop_numbers.operations_of(data)
    index = {(j, k): i for i, (j, k, _, _) in enumerate(ops)}
    last = [index[j, len(job) - 1] for j, job in enumerate(data["operations"])]
    pairs = [(a, b) for a, b in itertools.combinations(range(len(ops)), 2) if ops[a][2] == ops[b][2]]
    blocks = [
        (i, begin, end)
        for i, (_, _, m, _) in enumerate(ops)
        for begin, end in job_shop_numbers.windows_of(data, spec, m)
    ]
    n_aux = {"min_makespan": 1, "min_max_lateness": 1, "min_total_tardiness": n_jobs}.get(spec.objective, 0)
    first_pair, first_block = len(ops), len(ops) + len(pairs)
    aux = first_block + len(blocks)
    n_vars = aux + n_aux
    rows, lower_bounds, upper_bounds = [], [], []

    def add(coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(n_vars)
        for i, v in coefficients.items():
            row[i] += v
        rows.append(row)
        lower_bounds.append(low)
        upper_bounds.append(high)

    def finish(j: int) -> tuple[int, int]:
        return last[j], ops[last[j]][3]

    cost = np.zeros(n_vars)
    lower, upper = np.zeros(n_vars), np.ones(n_vars)
    integrality = np.ones(n_vars)
    upper[: len(ops)] = [horizon - p for _, _, _, p in ops]
    release = job_shop_numbers.release_of(data, spec)
    for j in range(n_jobs):
        lower[index[j, 0]] = release[j]
    for u, v, w in job_shop_numbers.job_edges(data, spec, index):
        add({v: 1, u: -1}, w, np.inf)
    for n, (a, b) in enumerate(pairs):
        add({a: 1, b: -1, first_pair + n: horizon}, -np.inf, horizon - ops[a][3])
        add({b: 1, a: -1, first_pair + n: -horizon}, -np.inf, -ops[b][3])
    for n, (i, begin, end) in enumerate(blocks):
        add({i: 1, first_block + n: -horizon}, -np.inf, begin - ops[i][3])
        add({i: 1, first_block + n: -horizon}, end - horizon, np.inf)
    if "deadline" in spec.constraints:
        for j in range(n_jobs):
            i, p = finish(j)
            upper[i] = min(upper[i], data["deadline"][j] - p)
    lower[aux:], upper[aux:], integrality[aux:] = -np.inf, np.inf, 0
    offset = 0
    if spec.objective == "min_weighted_completion":
        for j in range(n_jobs):
            i, p = finish(j)
            cost[i] = data["weight"][j]
            offset += data["weight"][j] * p
    elif spec.objective == "min_total_tardiness":
        cost[aux:] = 1
        lower[aux:] = 0
        for j in range(n_jobs):
            i, p = finish(j)
            add({aux + j: 1, i: -1}, p - data["due"][j], np.inf)
    else:
        cost[aux] = 1
        for j in range(n_jobs):
            i, p = finish(j)
            due = data["due"][j] if spec.objective == "min_max_lateness" else 0
            add({aux: 1, i: -1}, p - due, np.inf)
    if np.any(lower > upper):
        return Result(INFEASIBLE, None, None)
    result = milp(
        cost,
        constraints=LinearConstraint(np.array(rows), lower_bounds, upper_bounds) if rows else None,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"job_shop MILP ended with status {result.status}: {result.message}")
    values = np.rint(result.x[: len(ops)]).astype(int)
    start = [[int(values[index[j, k]]) for k in range(len(job))] for j, job in enumerate(data["operations"])]
    return Result(OPTIMAL, int(round(result.fun + offset)), {"start": start})


def solve_bin_packing(data: dict, spec: Spec) -> Result:
    n_items, n_bins, sizes = data["n_items"], data["n_bins"], data["size"]
    n_assign = n_items * n_bins
    n_vars = n_assign + n_bins + (1 if spec.objective == "min_max_load" else 0)
    rows, lower_bounds, upper_bounds = [], [], []

    def add(coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(n_vars)
        for i, v in coefficients.items():
            row[i] += v
        rows.append(row)
        lower_bounds.append(low)
        upper_bounds.append(high)

    def x(i: int, b: int) -> int:
        return i * n_bins + b

    def load(b: int) -> dict[int, float]:
        return {x(i, b): sizes[i] for i in range(n_items)}

    cost = np.zeros(n_vars)
    lower, upper = np.zeros(n_vars), np.ones(n_vars)
    integrality = np.ones(n_vars)
    packed_low = 0 if spec.objective == bin_packing_numbers.OPTIONAL_PACKING else 1
    for i in range(n_items):
        add({x(i, b): 1 for b in range(n_bins)}, packed_low, 1)
    for b in range(n_bins):
        add(load(b), -np.inf, data["capacity"])
        add({**{x(i, b): -1 for i in range(n_items)}, n_assign + b: 1}, -np.inf, 0)
        for i in range(n_items):
            add({x(i, b): 1, n_assign + b: -1}, -np.inf, 0)
    if spec.objective == "min_bins":
        cost[n_assign : n_assign + n_bins] = 1
    elif spec.objective == "min_cost":
        cost[n_assign : n_assign + n_bins] = data["open_cost"]
    elif spec.objective == "min_max_load":
        cost[-1] = 1
        upper[-1] = np.inf
        integrality[-1] = 0
        for b in range(n_bins):
            add({**load(b), n_vars - 1: -1}, -np.inf, 0)
    else:
        for i in range(n_items):
            for b in range(n_bins):
                cost[x(i, b)] = -data["value"][i]
    for b in range(n_bins):
        for i, j in data["conflicts"] if "conflicts" in spec.constraints else []:
            add({x(i, b): 1, x(j, b): 1}, -np.inf, 1)
        for i, j in data["together"] if "together" in spec.constraints else []:
            add({x(i, b): 1, x(j, b): -1}, 0, 0)
        if "max_items_per_bin" in spec.constraints:
            add({x(i, b): 1 for i in range(n_items)}, -np.inf, data["max_items_per_bin"])
        if "bin_capacity" in spec.constraints:
            add(load(b), -np.inf, data["bin_capacity"][b])
    for i, b in data["forbidden"] if "forbidden" in spec.constraints else []:
        upper[x(i, b)] = 0
    add_milp_rows(active_shared(data, spec.constraints), lambda b: n_assign + b, add)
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
        raise TimeoutError(f"bin_packing MILP ended with status {result.status}: {result.message}")
    objective = -result.fun if spec.objective in FAMILIES["bin_packing"].maximized else result.fun
    assign = np.rint(result.x[:n_assign]).reshape(n_items, n_bins)
    placed = [int(np.argmax(row)) if row.max() > 0 else -1 for row in assign]
    return Result(OPTIMAL, int(round(objective)), {"bin": placed})


def solve_graph_coloring(data: dict, spec: Spec) -> Result:
    n_vertices, n_colors = data["n_vertices"], data["n_colors"]
    n_x = n_vertices * n_colors
    extra = n_colors if spec.objective == "min_colors" else 1 if spec.objective == "min_max_class_size" else 0
    n_vars = n_x + extra
    rows, lower_bounds, upper_bounds = [], [], []

    def x(v: int, c: int) -> int:
        return c * n_vertices + v

    def add(coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(n_vars)
        for i, value in coefficients.items():
            row[i] += value
        rows.append(row)
        lower_bounds.append(low)
        upper_bounds.append(high)

    cost = np.zeros(n_vars)
    lower, upper = np.zeros(n_vars), np.ones(n_vars)
    integrality = np.ones(n_vars)
    if spec.objective == "min_colors":
        cost[n_x:] = 1
        for v, c in itertools.product(range(n_vertices), range(n_colors)):
            add({x(v, c): 1, n_x + c: -1}, -np.inf, 0)
    elif spec.objective == "min_cost":
        for v, c in itertools.product(range(n_vertices), range(n_colors)):
            cost[x(v, c)] = data["cost"][v][c]
    elif spec.objective == "min_max_class_size":
        cost[n_x] = 1
        upper[n_x] = np.inf
        integrality[n_x] = 0
        for c in range(n_colors):
            add({**{x(v, c): 1 for v in range(n_vertices)}, n_x: -1}, -np.inf, 0)
    else:
        for v, c in itertools.product(range(n_vertices), range(n_colors)):
            cost[x(v, c)] = -data["weight"][v]
    for v in range(n_vertices):
        add({x(v, c): 1 for c in range(n_colors)}, 0 if graph_coloring_numbers.optional_of(spec) else 1, 1)
    for (u, v), c in itertools.product(data["edges"], range(n_colors)):
        add({x(u, c): 1, x(v, c): 1}, -np.inf, 1)
    for v, c in graph_coloring_numbers.active(data, spec, "precolored"):
        lower[x(v, c)] = 1
    for v, c in graph_coloring_numbers.active(data, spec, "forbidden"):
        upper[x(v, c)] = 0
    for c, cap in enumerate(graph_coloring_numbers.active(data, spec, "color_capacity")):
        add({x(v, c): 1 for v in range(n_vertices)}, -np.inf, cap)
    for (u, v), c in itertools.product(graph_coloring_numbers.active(data, spec, "same_color"), range(n_colors)):
        add({x(u, c): 1, x(v, c): -1}, 0, 0)
    for u, v, gap in graph_coloring_numbers.active(data, spec, "separation"):
        for c, d in itertools.product(range(n_colors), repeat=2):
            if abs(c - d) < gap:
                add({x(u, c): 1, x(v, d): 1}, -np.inf, 1)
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
        raise TimeoutError(f"graph_coloring MILP ended with status {result.status}: {result.message}")
    picked = np.rint(result.x[:n_x]).reshape(n_colors, n_vertices)
    color = [
        int(picked[:, v].argmax()) if picked[:, v].any() else graph_coloring_numbers.UNCOLORED
        for v in range(n_vertices)
    ]
    objective = -result.fun if spec.objective in FAMILIES["graph_coloring"].maximized else result.fun
    return Result(OPTIMAL, int(round(objective)), {"color": color})


def solve_transportation(data: dict, spec: Spec) -> Result:
    n_suppliers, n_customers = data["n_suppliers"], data["n_customers"]
    n_routes = n_suppliers * n_customers
    bottleneck = spec.objective == "min_bottleneck_cost"
    n_vars = 2 * n_routes + (1 if bottleneck else 0)
    rows, lower_bounds, upper_bounds = [], [], []

    def add(coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(n_vars)
        for i, v in coefficients.items():
            row[i] += v
        rows.append(row)
        lower_bounds.append(low)
        upper_bounds.append(high)

    def ship(s: int, c: int) -> int:
        return s * n_customers + c

    def use(s: int, c: int) -> int:
        return n_routes + ship(s, c)

    routes = list(itertools.product(range(n_suppliers), range(n_customers)))
    cost = np.zeros(n_vars)
    upper = np.ones(n_vars)
    integrality = np.ones(n_vars)
    lot = data["min_shipment"] if "min_shipment" in spec.constraints else 1
    for s, c in routes:
        bound = transportation_numbers.route_bound(data, spec, s, c)
        upper[ship(s, c)] = bound
        add({ship(s, c): 1, use(s, c): -bound}, -np.inf, 0)
        add({ship(s, c): 1, use(s, c): -lot}, 0, np.inf)
    if spec.objective in ("min_cost", "min_cost_fixed_charge"):
        for s, c in routes:
            cost[ship(s, c)] = data["cost"][s][c]
    if spec.objective == "min_cost_fixed_charge":
        for s, c in routes:
            cost[use(s, c)] = data["fixed_cost"][s][c]
    if spec.objective == "max_profit":
        for s, c in routes:
            cost[ship(s, c)] = data["cost"][s][c] - data["price"][c]
    if bottleneck:
        cost[-1] = 1
        upper[-1] = np.inf
        integrality[-1] = 0
        for s, c in routes:
            add({n_vars - 1: 1, use(s, c): -data["cost"][s][c]}, 0, np.inf)
    for s in range(n_suppliers):
        add({ship(s, c): 1 for c in range(n_customers)}, -np.inf, data["supply"][s])
        if "min_usage" in spec.constraints:
            add({ship(s, c): 1 for c in range(n_customers)}, data["min_usage"][s], np.inf)
    for c in range(n_customers):
        low = 0 if spec.objective == "max_profit" else data["demand"][c]
        add({ship(s, c): 1 for s in range(n_suppliers)}, low, data["demand"][c])
        if "max_sources" in spec.constraints:
            add({use(s, c): 1 for s in range(n_suppliers)}, -np.inf, data["max_sources"][c])
    add_milp_rows(active_shared(data, spec.constraints), lambda i: n_routes + i, add)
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
        raise TimeoutError(f"transportation MILP ended with status {result.status}: {result.message}")
    values = np.rint(result.x[:n_routes]).astype(int).reshape(n_suppliers, n_customers)
    objective = -result.fun if spec.objective in FAMILIES["transportation"].maximized else result.fun
    return Result(OPTIMAL, int(round(objective)), {"ship": values.tolist()})


def solve_facility_location(data: dict, spec: Spec) -> Result:
    n_sites, n_customers = data["n_sites"], data["n_customers"]
    distance = data["distance"]
    n_x = n_sites * n_customers
    n_vars = n_sites + n_x + (1 if spec.objective == "p_center" else 0)
    rows, lower_bounds, upper_bounds = [], [], []

    def x(s: int, c: int) -> int:
        return n_sites + s * n_customers + c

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
    if spec.objective in ("min_total_cost", "p_median"):
        for s in range(n_sites):
            for c in range(n_customers):
                cost[x(s, c)] = data["demand"][c] * distance[s][c]
    if spec.objective == "min_total_cost":
        cost[:n_sites] = data["opening_cost"]
    if spec.objective in facility_location_numbers.P_OBJECTIVES:
        add(dict.fromkeys(range(n_sites), 1), data["p"], data["p"])
    if spec.objective == "p_center":
        peak = n_sites + n_x
        cost[peak] = 1
        upper[peak] = np.inf
        integrality[peak] = 0
        for c in range(n_customers):
            add({**{x(s, c): distance[s][c] for s in range(n_sites)}, peak: -1}, -np.inf, 0)
    if spec.objective == "max_covered_demand":
        radius = data["coverage_radius"]
        for s in range(n_sites):
            for c in range(n_customers):
                if distance[s][c] <= radius:
                    cost[x(s, c)] = -data["demand"][c]
        add({s: data["opening_cost"][s] for s in range(n_sites)}, -np.inf, data["opening_budget"])
    for c in range(n_customers):
        add({x(s, c): 1 for s in range(n_sites)}, 1, 1)
        for s in range(n_sites):
            add({x(s, c): 1, s: -1}, -np.inf, 0)
            if "max_distance" in spec.constraints and distance[s][c] > data["max_distance"]:
                upper[x(s, c)] = 0
    if "capacity" in spec.constraints:
        for s in range(n_sites):
            add({x(s, c): data["demand"][c] for c in range(n_customers)}, -np.inf, data["capacity"][s])
    if "max_sites" in spec.constraints:
        add(dict.fromkeys(range(n_sites), 1), -np.inf, data["max_sites"])
    for s, c in facility_location_numbers.active(data, spec, "forbidden"):
        upper[x(s, c)] = 0
    for s in facility_location_numbers.active(data, spec, "must_open"):
        lower[s] = 1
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
        raise TimeoutError(f"facility_location MILP ended with status {result.status}: {result.message}")
    values = np.rint(result.x)
    assign = values[n_sites : n_sites + n_x].reshape(n_sites, n_customers).argmax(axis=0)
    objective = -result.fun if spec.objective in FAMILIES["facility_location"].maximized else result.fun
    solution = {"open": [int(v) for v in values[:n_sites]], "assign": [int(s) for s in assign]}
    return Result(OPTIMAL, int(round(objective)), solution)


SOLVERS = {
    "assignment": solve_assignment,
    "production_planning": solve_production_planning,
    "knapsack": solve_knapsack,
    "set_cover": solve_set_cover,
    "job_shop": solve_job_shop,
    "bin_packing": solve_bin_packing,
    "graph_coloring": solve_graph_coloring,
    "transportation": solve_transportation,
    "facility_location": solve_facility_location,
}
