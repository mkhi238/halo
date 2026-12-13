"""Exact optimum of an instance from each family's reference MILP model (HiGHS)."""

import itertools
from collections.abc import Callable

import numpy as np
from scipy.optimize import Bounds, milp

from src.data.generate_numbers import aircraft_landing as aircraft_landing_numbers
from src.data.generate_numbers import assignment as assignment_numbers
from src.data.generate_numbers import bin_packing as bin_packing_numbers
from src.data.generate_numbers import cutting_stock as cutting_stock_numbers
from src.data.generate_numbers import diet as diet_numbers
from src.data.generate_numbers import facility_location as facility_location_numbers
from src.data.generate_numbers import flow_shop as flow_shop_numbers
from src.data.generate_numbers import graph_coloring as graph_coloring_numbers
from src.data.generate_numbers import job_shop as job_shop_numbers
from src.data.generate_numbers import knapsack as knapsack_numbers
from src.data.generate_numbers import production_planning as production_planning_numbers
from src.data.generate_numbers import set_cover as set_cover_numbers
from src.data.generate_numbers import transportation as transportation_numbers
from src.data.generate_numbers.choice_constraints import active_shared
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms.milp_rows import Rows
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
    rows = Rows(n_vars)

    def x(a: int, t: int) -> int:
        return a * n_tasks + t

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    def x(v: int, c: int) -> int:
        return c * n_vertices + v

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    add = rows.add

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
        constraints=rows.constraint(),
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
    rows = Rows(n_vars)

    def x(s: int, c: int) -> int:
        return n_sites + s * n_customers + c

    add = rows.add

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
        constraints=rows.constraint(),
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


def _solve_continuous(
    family: str, spec: Spec, cost: np.ndarray, rows: Rows, upper: np.ndarray
) -> tuple[Result | None, np.ndarray | None]:
    """Solve a model in continuous nonnegative variables; the cost is negated here for a maximized objective."""
    sign = -1.0 if spec.objective in FAMILIES[family].maximized else 1.0
    result = milp(
        sign * cost,
        constraints=rows.constraint(),
        bounds=Bounds(np.zeros(len(cost)), upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None), None
    if result.status != 0:
        raise TimeoutError(f"{family} MILP ended with status {result.status}: {result.message}")
    return None, np.maximum(result.x, 0.0)


def solve_product_mix(data: dict, spec: Spec) -> Result:
    n = data["n_products"]
    eye = np.eye(n)
    upper = np.full(n, np.inf)
    rows = Rows(n)
    for usage, capacity in zip(data["usage"], data["capacity"], strict=True):
        rows.add_vector(np.array(usage, dtype=float), -np.inf, capacity)
    if spec.objective == "min_cost":
        cost = np.array(data["cost"], dtype=float)
        rows.add_vector(np.array(data["revenue"], dtype=float), data["target_revenue"], np.inf)
    else:
        cost = np.array(data["profit"], dtype=float) if spec.objective == "max_profit" else np.ones(n)
    if "demand_cap" in spec.constraints:
        upper = np.array(data["max_demand"], dtype=float)
    if "min_production" in spec.constraints:
        for p, least in enumerate(data["min_make"]):
            rows.add_vector(eye[p], least, np.inf)
    if "share_limit" in spec.constraints:
        for p, share in enumerate(data["max_share"]):
            rows.add_vector(eye[p] - share, -np.inf, 0)
    if "ratio" in spec.constraints:
        for p, q, ratio in data["ratios"]:
            rows.add_vector(eye[p] - ratio * eye[q], 0, np.inf)
    if "min_total" in spec.constraints:
        rows.add_vector(np.ones(n), data["min_total"], np.inf)
    failed, x = _solve_continuous("product_mix", spec, cost, rows, upper)
    return failed or Result(OPTIMAL, float(cost @ x), {"make": x.tolist()})


def solve_blending(data: dict, spec: Spec) -> Result:
    n, batch = data["n_ingredients"], data["batch"]
    eye = np.eye(n)
    content = np.array(data["content"], dtype=float)
    upper = np.full(n, np.inf)
    rows = Rows(n)
    rows.add_vector(np.ones(n), batch, batch)
    for q, least in enumerate(data["min_content"]):
        rows.add_vector(content[:, q], least * batch, np.inf)
    cost = np.array(data["cost"], dtype=float)
    if spec.objective == "max_quality":
        rows.add_vector(cost, -np.inf, data["budget"])
        cost = content[:, 0]
    if "max_content" in spec.constraints:
        for q, most in enumerate(data["max_content"]):
            rows.add_vector(content[:, q], -np.inf, most * batch)
    if "availability" in spec.constraints:
        upper = np.minimum(upper, data["stock"])
    if "max_share" in spec.constraints:
        upper = np.minimum(upper, np.array(data["max_share"]) * batch)
    if "min_use" in spec.constraints:
        for i, least in enumerate(data["min_use"]):
            rows.add_vector(eye[i], least, np.inf)
    if "ratio" in spec.constraints:
        for i, j, ratio in data["ratios"]:
            rows.add_vector(eye[i] - ratio * eye[j], 0, np.inf)
    failed, x = _solve_continuous("blending", spec, cost, rows, upper)
    return failed or Result(OPTIMAL, float(cost @ x), {"amount": x.tolist()})


def solve_bulk_shipping(data: dict, spec: Spec) -> Result:
    n_s, n_d = data["n_sources"], data["n_sinks"]
    balanced = spec.objective != "max_profit"
    min_load = spec.objective == "min_max_source_load"
    n_vars = n_s * n_d + (1 if min_load else 0)
    upper = np.full(n_vars, np.inf)
    rows = Rows(n_vars)
    add = rows.add

    def x(s: int, d: int) -> int:
        return s * n_d + d

    for s in range(n_s):
        total = {x(s, d): 1 for d in range(n_d)}
        add(total, -np.inf, data["supply"][s])
        if "min_usage" in spec.constraints:
            add(total, data["min_usage"][s], np.inf)
        if min_load:
            add({**total, n_s * n_d: -1}, -np.inf, 0)
    for d in range(n_d):
        add({x(s, d): 1 for s in range(n_s)}, data["demand"][d] if balanced else -np.inf, data["demand"][d])
    if "route_capacity" in spec.constraints:
        upper[: n_s * n_d] = np.array(data["route_capacity"], dtype=float).ravel()
    if "source_share" in spec.constraints:
        for s in range(n_s):
            for d in range(n_d):
                add({x(s, d): 1}, -np.inf, data["max_source_share"] * data["demand"][d])
    if "sink_ratio" in spec.constraints:
        for s, a, b, ratio in data["ratios"]:
            add({x(s, a): 1, x(s, b): -ratio}, 0, np.inf)
    cost = np.zeros(n_vars)
    if min_load:
        cost[-1] = 1
    else:
        unit = np.array(data["cost"], dtype=float)
        cost[:] = (np.array(data["price"], dtype=float) - unit if spec.objective == "max_profit" else unit).ravel()
    failed, values = _solve_continuous("bulk_shipping", spec, cost, rows, upper)
    if failed:
        return failed
    flow = values[: n_s * n_d].reshape(n_s, n_d)
    return Result(OPTIMAL, float(cost @ values), {"flow": flow.tolist()})


def solve_tsp(data: dict, spec: Spec) -> Result:
    n, cost_matrix = data["n_cities"], data["cost"]
    longest = spec.objective == "min_max_leg"
    n_vars = n * n + n + (1 if longest else 0)
    rows = Rows(n_vars)
    add = rows.add

    def arc(i: int, j: int) -> int:
        return i * n + j

    def position(c: int) -> int:
        return n * n + c

    cities = range(n)
    pairs = [(i, j) for i in cities for j in cities if i != j]
    cost = np.zeros(n_vars)
    lower, upper = np.zeros(n_vars), np.ones(n_vars)
    integrality = np.ones(n_vars)
    for c in cities:
        upper[arc(c, c)] = 0
        lower[position(c)], upper[position(c)] = (0, 0) if c == 0 else (1, n - 1)
        integrality[position(c)] = 0
    if longest:
        cost[-1], upper[-1], integrality[-1] = 1, np.inf, 0
        for i, j in pairs:
            add({n_vars - 1: 1, arc(i, j): -cost_matrix[i][j]}, 0, np.inf)
    else:
        for i, j in pairs:
            cost[arc(i, j)] = cost_matrix[i][j]
    for c in cities:
        add({arc(c, j): 1 for j in cities if j != c}, 1, 1)
    for c in cities:
        add({arc(i, c): 1 for i in cities if i != c}, 1, 1)
    for i, j in pairs:
        if i != 0 and j != 0:
            add({position(i): 1, position(j): -1, arc(i, j): n}, -np.inf, n - 1)
    for i, j in data["forbidden"] if "forbidden" in spec.constraints else []:
        add({arc(i, j): 1}, 0, 0)
    for a, b in data["precedence"] if "precedence" in spec.constraints else []:
        add({position(a): 1, position(b): -1}, -np.inf, -1)
    for i, j in data["must_follow"] if "must_follow" in spec.constraints else []:
        add({arc(i, j): 1}, 1, 1)
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=integrality,
        bounds=Bounds(lower, upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"tsp MILP ended with status {result.status}: {result.message}")
    successor = {i: j for i, j in pairs if result.x[arc(i, j)] > 0.5}
    tour = [0]
    while len(tour) < n and tour[-1] in successor:
        tour.append(successor[tour[-1]])
    return Result(OPTIMAL, int(round(result.fun)), {"tour": tour})


def solve_network_flow(data: dict, spec: Spec) -> Result:
    n, capacity = data["n_nodes"], data["capacity"]
    n_arcs = n * n
    rows = Rows(2 * n_arcs)
    add = rows.add

    def flow(i: int, j: int) -> int:
        return i * n + j

    def used(i: int, j: int) -> int:
        return n_arcs + flow(i, j)

    arcs = list(itertools.product(range(n), repeat=2))
    cost = np.zeros(2 * n_arcs)
    upper = np.ones(2 * n_arcs)
    for i, j in arcs:
        upper[flow(i, j)] = capacity[i][j]
        add({flow(i, j): 1, used(i, j): -capacity[i][j]}, -np.inf, 0)

    def net(i: int) -> dict[int, float]:
        return {flow(i, j): 1 for j in range(n) if j != i} | {flow(j, i): -1 for j in range(n) if j != i}

    if spec.objective == "max_flow":
        cost[[flow(data["source"], j) for j in range(n)]] -= 1
        cost[[flow(j, data["source"]) for j in range(n)]] += 1
        for i in range(n):
            if i not in (data["source"], data["sink"]):
                add(net(i), 0, 0)
    else:
        for i, j in arcs:
            cost[flow(i, j)] = data["cost"][i][j]
        for i in range(n):
            add(net(i), data["supply"][i], data["supply"][i])
    if "node_capacity" in spec.constraints:
        for i in range(n):
            add({flow(j, i): 1 for j in range(n)}, -np.inf, data["node_capacity"][i])
    if "min_shipment" in spec.constraints:
        for i, j in arcs:
            add({flow(i, j): 1, used(i, j): -data["min_shipment"]}, 0, np.inf)
    if "max_arcs" in spec.constraints:
        add({used(i, j): 1 for i, j in arcs}, -np.inf, data["max_arcs"])
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(2 * n_arcs),
        bounds=Bounds(np.zeros(2 * n_arcs), upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"network_flow MILP ended with status {result.status}: {result.message}")
    objective = -result.fun if spec.objective == "max_flow" else result.fun
    values = np.rint(result.x[:n_arcs]).astype(int).reshape(n, n)
    return Result(OPTIMAL, int(round(objective)), {"flow": values.tolist()})


def solve_diet(data: dict, spec: Spec) -> Result:
    n, m, content = data["n_foods"], data["n_nutrients"], data["content"]
    rows = Rows(2 * n)
    add = rows.add
    bounds = [diet_numbers.serving_bound(data, spec, f) for f in range(n)]
    for f in range(n):
        add({f: 1, n + f: -bounds[f]}, -np.inf, 0)
        add({f: 1, n + f: -1}, 0, np.inf)
    for k in range(m):
        add({f: content[f][k] for f in range(n)}, data["requirement"][k], np.inf)
    if "max_servings" in spec.constraints:
        for f in range(n):
            add({f: 1}, -np.inf, data["max_servings"][f])
    if "nutrient_cap" in spec.constraints:
        for k in range(m):
            add({f: content[f][k] for f in range(n)}, -np.inf, data["nutrient_cap"][k])
    if "min_variety" in spec.constraints:
        add({n + f: 1 for f in range(n)}, data["min_variety"], np.inf)
    if "exclusive" in spec.constraints:
        for a, b in data["exclusive"]:
            add({n + a: 1, n + b: 1}, -np.inf, 1)
    if "total_servings" in spec.constraints:
        add(dict.fromkeys(range(n), 1), -np.inf, data["serving_limit"])
    cost = np.zeros(2 * n)
    if spec.objective == "max_nutrient":
        add({f: data["cost"][f] for f in range(n)}, -np.inf, data["budget"])
        cost[:n] = [-content[f][0] for f in range(n)]
    else:
        cost[:n] = data["cost"] if spec.objective == "min_cost" else 1
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(2 * n),
        bounds=Bounds(np.zeros(2 * n), np.array([*bounds, *[1] * n])),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"diet MILP ended with status {result.status}: {result.message}")
    objective = -result.fun if spec.objective == "max_nutrient" else result.fun
    return Result(OPTIMAL, int(round(objective)), {"servings": np.rint(result.x[:n]).astype(int).tolist()})


def solve_aircraft_landing(data: dict, spec: Spec) -> Result:
    n, target = data["n_planes"], data["target"]
    pairs = list(itertools.combinations(range(n), 2))
    early, tardy, late = n, 2 * n, 3 * n
    before = {pair: 4 * n + k for k, pair in enumerate(pairs)}
    gap = makespan = 4 * n + len(pairs)
    n_vars = gap + 1
    rows = Rows(n_vars)
    add = rows.add
    span = aircraft_landing_numbers.horizon(data)
    lower, upper = np.zeros(n_vars), np.full(n_vars, float(span))
    lower[:n], upper[:n] = data["earliest"], data["latest"]
    upper[late : 4 * n + len(pairs)] = 1
    if "separation" in spec.constraints or spec.objective == "max_min_gap":
        for a, b in pairs:
            first_gap = data["separation"][a][b] if "separation" in spec.constraints else 0
            second_gap = data["separation"][b][a] if "separation" in spec.constraints else 0
            add({b: 1, a: -1, before[a, b]: -span}, first_gap - span, np.inf)
            add({a: 1, b: -1, before[a, b]: span}, second_gap, np.inf)
            if spec.objective == "max_min_gap":
                add({b: 1, a: -1, gap: -1, before[a, b]: -span}, -span, np.inf)
                add({a: 1, b: -1, gap: -1, before[a, b]: span}, 0, np.inf)
    if "fixed_order" in spec.constraints:
        for p in range(n - 1):
            add({p + 1: 1, p: -1}, 1, np.inf)
    if "precedence" in spec.constraints:
        for a, b in data["precedence"]:
            add({b: 1, a: -1}, 1, np.inf)
    for p in range(n):
        add({p: 1, late + p: -span}, -np.inf, target[p])
        add({early + p: 1, p: 1}, target[p], np.inf)
        add({tardy + p: 1, p: -1}, -target[p], np.inf)
    if "max_late" in spec.constraints:
        add({late + p: 1 for p in range(n)}, -np.inf, data["max_late"])
    if "max_delay" in spec.constraints:
        for p in range(n):
            add({p: 1}, -np.inf, target[p] + data["max_delay"])
    cost = np.zeros(n_vars)
    if spec.objective == "max_min_gap":
        cost[gap] = -1
    elif spec.objective == "min_makespan":
        upper[makespan] = max(data["latest"])
        for p in range(n):
            add({makespan: 1, p: -1}, 0, np.inf)
        cost[makespan] = 1
    else:
        cost[early : 2 * n] = data["early_penalty"]
        cost[tardy : 3 * n] = data["late_penalty"]
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(n_vars),
        bounds=Bounds(lower, upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"aircraft_landing MILP ended with status {result.status}: {result.message}")
    objective = -result.fun if spec.objective == "max_min_gap" else result.fun
    return Result(OPTIMAL, int(round(objective)), {"landing": np.rint(result.x[:n]).astype(int).tolist()})


def solve_facility_dispersion(data: dict, spec: Spec) -> Result:
    n, distance = data["n_sites"], data["distance"]
    pairs = list(itertools.combinations(range(n), 2))
    both = {pair: n + k for k, pair in enumerate(pairs)}
    nearest = n + len(pairs)
    n_vars = nearest + 1
    rows = Rows(n_vars)
    add = rows.add
    farthest = max(max(row) for row in distance)
    add(dict.fromkeys(range(n), 1), data["p"], data["p"])
    if "forbidden_pairs" in spec.constraints:
        for a, b in data["forbidden_pairs"]:
            add({a: 1, b: 1}, -np.inf, 1)
    if "must_open" in spec.constraints:
        for s in data["must_open"]:
            add({s: 1}, 1, 1)
    if "site_budget" in spec.constraints:
        add({s: data["cost"][s] for s in range(n)}, -np.inf, data["budget"])
    if "min_distance" in spec.constraints:
        for a, b in pairs:
            if distance[a][b] < data["min_distance"]:
                add({a: 1, b: 1}, -np.inf, 1)
    if "region_cap" in spec.constraints:
        for r in set(data["region"]):
            add({s: 1 for s in range(n) if data["region"][s] == r}, -np.inf, data["region_cap"])
    cost = np.zeros(n_vars)
    if spec.objective == "max_min":
        for a, b in pairs:
            add({nearest: 1, a: farthest, b: farthest}, -np.inf, distance[a][b] + 2 * farthest)
        cost[nearest] = -1
    else:
        for (a, b), k in both.items():
            add({k: 1, a: -1}, -np.inf, 0)
            add({k: 1, b: -1}, -np.inf, 0)
            cost[k] = -distance[a][b]
    upper = np.ones(n_vars)
    upper[nearest] = farthest
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(n_vars),
        bounds=Bounds(np.zeros(n_vars), upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"facility_dispersion MILP ended with status {result.status}: {result.message}")
    selected = [s for s in range(n) if result.x[s] > 0.5]
    return Result(OPTIMAL, int(round(-result.fun)), {"selected": selected})


def solve_flow_shop(data: dict, spec: Spec) -> Result:
    n, m, processing = data["n_jobs"], data["n_machines"], data["processing"]
    pairs = list(itertools.combinations(range(n), 2))
    shared = "permutation" in spec.constraints
    n_orders = len(pairs) if shared else len(pairs) * m

    def start(j: int, k: int) -> int:
        return j * m + k

    def first(pair_index: int, k: int) -> int:
        return n * m + (pair_index if shared else pair_index * m + k)

    makespan = n * m + n_orders
    tardy = makespan + 1
    n_vars = tardy + n
    rows = Rows(n_vars)
    add = rows.add
    span = flow_shop_numbers.horizon(data)
    upper = np.full(n_vars, float(span))
    upper[n * m : makespan] = 1
    for i, (a, b) in enumerate(pairs):
        for k in range(m):
            add({start(b, k): 1, start(a, k): -1, first(i, k): -span}, processing[a][k] - span, np.inf)
            add({start(a, k): 1, start(b, k): -1, first(i, k): span}, processing[b][k], np.inf)
    for j in range(n):
        for k in range(m - 1):
            high = processing[j][k] if "no_wait" in spec.constraints else np.inf
            add({start(j, k + 1): 1, start(j, k): -1}, processing[j][k], high)
    if "release" in spec.constraints:
        for j in range(n):
            add({start(j, 0): 1}, data["release"][j], np.inf)
    if "deadline" in spec.constraints:
        for j in range(n):
            add({start(j, m - 1): 1}, -np.inf, data["deadline"][j] - processing[j][m - 1])
    if "precedence" in spec.constraints:
        for a, b in data["precedence"]:
            for k in range(m):
                add({start(b, k): 1, start(a, k): -1}, processing[a][k], np.inf)
    cost = np.zeros(n_vars)
    if spec.objective == "min_makespan":
        for j in range(n):
            add({makespan: 1, start(j, m - 1): -1}, processing[j][m - 1], np.inf)
        cost[makespan] = 1
    elif spec.objective == "min_total_completion":
        cost[[start(j, m - 1) for j in range(n)]] = 1
    else:
        for j in range(n):
            add({tardy + j: 1, start(j, m - 1): -1}, processing[j][m - 1] - data["due"][j], np.inf)
        cost[tardy:] = 1
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(n_vars),
        bounds=Bounds(np.zeros(n_vars), upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"flow_shop MILP ended with status {result.status}: {result.message}")
    objective = result.fun
    if spec.objective == "min_total_completion":
        objective += sum(processing[j][m - 1] for j in range(n))
    starts = np.rint(result.x[: n * m]).astype(int).reshape(n, m)
    return Result(OPTIMAL, int(round(objective)), {"start": starts.tolist()})


def solve_unit_commitment(data: dict, spec: Spec) -> Result:
    n, horizon = data["n_units"], data["n_periods"]
    units, periods = range(n), range(horizon)
    cells = n * horizon

    def on(u: int, t: int) -> int:
        return u * horizon + t

    def output(u: int, t: int) -> int:
        return cells + on(u, t)

    def start(u: int, t: int) -> int:
        return 2 * cells + on(u, t)

    rows = Rows(3 * cells)
    add = rows.add
    upper = np.ones(3 * cells)
    for u, t in itertools.product(units, periods):
        upper[output(u, t)] = data["max_output"][u]
        add({output(u, t): 1, on(u, t): -data["min_output"][u]}, 0, np.inf)
        add({output(u, t): 1, on(u, t): -data["max_output"][u]}, -np.inf, 0)
        add({start(u, t): 1, on(u, t): -1} | ({on(u, t - 1): 1} if t else {}), 0, np.inf)
    for t in periods:
        add({output(u, t): 1 for u in units}, data["demand"][t], np.inf)
    if "reserve" in spec.constraints:
        for t in periods:
            add({on(u, t): data["max_output"][u] for u in units}, data["demand"][t] + data["reserve"][t], np.inf)
    if "ramp" in spec.constraints:
        for u, t in itertools.product(units, periods):
            change = {output(u, t): 1} | ({output(u, t - 1): -1} if t else {})
            add(change, -data["ramp"][u], data["ramp"][u])
    if "must_run" in spec.constraints:
        for u, t in itertools.product(data["must_run"], periods):
            add({on(u, t): 1}, 1, 1)
    cost = np.zeros(3 * cells)
    if spec.objective == "min_startups":
        cost[2 * cells :] = 1
    elif spec.objective == "min_units_on":
        cost[:cells] = 1
    else:
        for u, t in itertools.product(units, periods):
            cost[on(u, t)] = data["fixed_cost"][u]
            cost[output(u, t)] = data["unit_cost"][u]
            cost[start(u, t)] = data["startup_cost"][u]
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(3 * cells),
        bounds=Bounds(np.zeros(3 * cells), upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"unit_commitment MILP ended with status {result.status}: {result.message}")
    values = np.rint(result.x[cells : 2 * cells]).astype(int).reshape(n, horizon)
    return Result(OPTIMAL, int(round(result.fun)), {"output": values.tolist()})


def solve_cutting_stock(data: dict, spec: Spec) -> Result:
    n, length, demand = data["n_items"], data["length"], data["demand"]
    rolls = [(s, k) for s in range(data["n_stocks"]) for k in range(cutting_stock_numbers.roll_bound(data))]
    width = 2 * n + 1
    n_vars = len(rolls) * width

    def used(r: int) -> int:
        return r * width

    def cut(r: int, i: int) -> int:
        return r * width + 1 + i

    def holds(r: int, i: int) -> int:
        return r * width + 1 + n + i

    rows = Rows(n_vars)
    add = rows.add
    upper = np.ones(n_vars)
    for r, (s, k) in enumerate(rolls):
        add({used(r): -data["stock_length"][s]} | {cut(r, i): length[i] for i in range(n)}, -np.inf, 0)
        for i in range(n):
            upper[cut(r, i)] = demand[i]
            add({cut(r, i): 1, holds(r, i): -demand[i]}, -np.inf, 0)
            add({cut(r, i): 1, holds(r, i): -1}, 0, np.inf)
        if k:
            add({used(r - 1): 1, used(r): -1}, 0, np.inf)
    for i in range(n):
        add({cut(r, i): 1 for r in range(len(rolls))}, demand[i], demand[i])
    if "piece_limit" in spec.constraints:
        for r in range(len(rolls)):
            add({cut(r, i): 1 for i in range(n)}, -np.inf, data["piece_limit"])
    if "stock_limit" in spec.constraints:
        for s in range(data["n_stocks"]):
            add({used(r): 1 for r, roll in enumerate(rolls) if roll[0] == s}, -np.inf, data["stock_limit"][s])
    if "incompatible" in spec.constraints:
        for r in range(len(rolls)):
            for a, b in data["incompatible"]:
                add({holds(r, a): 1, holds(r, b): 1}, -np.inf, 1)
    if "max_types" in spec.constraints:
        for r in range(len(rolls)):
            add({holds(r, i): 1 for i in range(n)}, -np.inf, data["max_types"])
    weight = {
        "min_rolls": [1] * data["n_stocks"],
        "min_cost": data.get("stock_cost"),
        "min_waste": data["stock_length"],
    }
    cost = np.zeros(n_vars)
    for r, (s, _) in enumerate(rolls):
        cost[used(r)] = weight[spec.objective][s]
    result = milp(
        cost,
        constraints=rows.constraint(),
        integrality=np.ones(n_vars),
        bounds=Bounds(np.zeros(n_vars), upper),
        options={"time_limit": TIME_LIMIT_SECONDS},
    )
    if result.status == 2:
        return Result(INFEASIBLE, None, None)
    if result.status != 0:
        raise TimeoutError(f"cutting_stock MILP ended with status {result.status}: {result.message}")
    x = np.rint(result.x).astype(int)
    chosen = [
        {"stock": s, "cuts": [int(x[cut(r, i)]) for i in range(n)]} for r, (s, _) in enumerate(rolls) if x[used(r)]
    ]
    objective = int(round(result.fun))
    if spec.objective == "min_waste":
        objective -= sum(d * size for d, size in zip(demand, length, strict=True))
    return Result(OPTIMAL, objective, {"rolls": chosen})


SOLVERS = {
    "product_mix": solve_product_mix,
    "blending": solve_blending,
    "bulk_shipping": solve_bulk_shipping,
    "assignment": solve_assignment,
    "production_planning": solve_production_planning,
    "knapsack": solve_knapsack,
    "set_cover": solve_set_cover,
    "job_shop": solve_job_shop,
    "bin_packing": solve_bin_packing,
    "graph_coloring": solve_graph_coloring,
    "transportation": solve_transportation,
    "facility_location": solve_facility_location,
    "tsp": solve_tsp,
    "network_flow": solve_network_flow,
    "diet": solve_diet,
    "aircraft_landing": solve_aircraft_landing,
    "facility_dispersion": solve_facility_dispersion,
    "flow_shop": solve_flow_shop,
    "unit_commitment": solve_unit_commitment,
    "cutting_stock": solve_cutting_stock,
}
