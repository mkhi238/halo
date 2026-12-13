"""Exact optimum of a small instance by enumerating every candidate solution."""

import itertools
import math

from src.data.generate_numbers import bin_packing as bin_packing_numbers
from src.data.generate_numbers import graph_coloring as graph_coloring_numbers
from src.data.generate_numbers import job_shop as job_shop_numbers
from src.data.generate_numbers import production_planning as production_planning_numbers
from src.data.generate_problem_framework.family_catalog import is_better
from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms.checker import (
    check_assignment,
    check_bin_packing,
    check_facility_location,
    check_graph_coloring,
    check_job_shop,
    check_knapsack,
    check_production_planning,
    check_set_cover,
    check_transportation,
    check_tsp,
)
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

ASSIGNMENT_BRUTE_FORCE_LIMIT = 5000
PRODUCTION_PLANNING_BRUTE_FORCE_LIMIT = 10000
KNAPSACK_BRUTE_FORCE_LIMIT = 4096
SET_COVER_BRUTE_FORCE_LIMIT = 4096
JOB_SHOP_BRUTE_FORCE_LIMIT = 1000
BIN_PACKING_BRUTE_FORCE_LIMIT = 4096
GRAPH_COLORING_BRUTE_FORCE_LIMIT = 5000
TRANSPORTATION_BRUTE_FORCE_LIMIT = 10000
FACILITY_LOCATION_BRUTE_FORCE_LIMIT = 5000
TSP_BRUTE_FORCE_LIMIT = 5040


def can_solve_assignment(data: dict) -> bool:
    return data["n_agents"] ** data["n_tasks"] <= ASSIGNMENT_BRUTE_FORCE_LIMIT


def solve_assignment(data: dict, spec: Spec) -> Result:
    best = None
    for assign in itertools.product(range(data["n_agents"]), repeat=data["n_tasks"]):
        objective = check_assignment(data, spec, {"assign": list(assign)})
        if objective is not None and (best is None or is_better("assignment", spec.objective, objective, best[0])):
            best = (objective, list(assign))
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], {"assign": best[1]})


def _production_planning_earliest_sales(data: dict, spec: Spec, produce: list[list[int]]) -> list[list[int]]:
    """Sales made as early as possible, keeping end_stock: they maximize sales at every period, so they are optimal."""
    initial, sell = production_planning_numbers.initial_of(data, spec), []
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


def can_solve_production_planning(data: dict) -> bool:
    plans = math.prod(math.comb(c + data["n_products"], data["n_products"]) for c in data["capacity"])
    return plans <= PRODUCTION_PLANNING_BRUTE_FORCE_LIMIT


def solve_production_planning(data: dict, spec: Spec) -> Result:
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
            solution["sell"] = _production_planning_earliest_sales(data, spec, produce)
        objective = check_production_planning(data, spec, solution)
        if objective is not None and (
            best is None or is_better("production_planning", spec.objective, objective, best[0])
        ):
            best = (objective, solution)
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], best[1])


def can_solve_knapsack(data: dict) -> bool:
    return 2 ** data["n_items"] <= KNAPSACK_BRUTE_FORCE_LIMIT


def solve_knapsack(data: dict, spec: Spec) -> Result:
    best = None
    for take in itertools.product((0, 1), repeat=data["n_items"]):
        objective = check_knapsack(data, spec, {"take": list(take)})
        if objective is not None and (best is None or is_better("knapsack", spec.objective, objective, best[0])):
            best = (objective, list(take))
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], {"take": best[1]})


def can_solve_set_cover(data: dict) -> bool:
    return 2 ** data["n_sets"] <= SET_COVER_BRUTE_FORCE_LIMIT


def solve_set_cover(data: dict, spec: Spec) -> Result:
    best = None
    for chosen in itertools.product((0, 1), repeat=data["n_sets"]):
        objective = check_set_cover(data, spec, {"chosen": list(chosen)})
        if objective is not None and (best is None or is_better("set_cover", spec.objective, objective, best[0])):
            best = (objective, list(chosen))
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], {"chosen": best[1]})


def can_solve_job_shop(data: dict) -> bool:
    counts = [
        sum(m == machine for _, _, m, _ in job_shop_numbers.operations_of(data))
        for machine in range(data["n_machines"])
    ]
    return math.prod(math.factorial(c) for c in counts) <= JOB_SHOP_BRUTE_FORCE_LIMIT


def solve_job_shop(data: dict, spec: Spec) -> Result:
    ops = job_shop_numbers.operations_of(data)
    index = {(j, k): i for i, (j, k, _, _) in enumerate(ops)}
    edges = job_shop_numbers.job_edges(data, spec, index)
    release = job_shop_numbers.release_of(data, spec)
    lowest = [release[j] if k == 0 else 0 for j, k, _, _ in ops]
    per_machine = [[i for i, op in enumerate(ops) if op[2] == m] for m in range(data["n_machines"])]
    best = None
    for sequences in itertools.product(*(itertools.permutations(group) for group in per_machine)):
        order = [(a, b, ops[a][3]) for seq in sequences for a, b in itertools.pairwise(seq)]
        times = _job_shop_earliest(data, spec, ops, edges + order, lowest)
        if times is None:
            continue
        solution = {
            "start": [[times[index[j, k]] for k in range(len(job))] for j, job in enumerate(data["operations"])]
        }
        objective = check_job_shop(data, spec, solution)
        if objective is not None and (best is None or is_better("job_shop", spec.objective, objective, best[0])):
            best = (objective, solution)
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], best[1])


def _job_shop_earliest(data: dict, spec: Spec, ops: list, edges: list, lowest: list[int]) -> list[int] | None:
    # Least fixpoint of monotone lower bounds: componentwise earliest, so optimal for every regular objective.
    times = list(lowest)
    changed = True
    while changed:
        changed = False
        for u, v, w in edges:
            if times[u] + w > times[v]:
                times[v], changed = times[u] + w, True
        for i, (_, _, m, p) in enumerate(ops):
            fitted = job_shop_numbers.fit(times[i], p, job_shop_numbers.windows_of(data, spec, m))
            if fitted > times[i]:
                times[i], changed = fitted, True
        if any(times[i] + p > data["horizon"] for i, (_, _, _, p) in enumerate(ops)):
            return None
    return times


def can_solve_bin_packing(data: dict) -> bool:
    return (data["n_bins"] + 1) ** data["n_items"] <= BIN_PACKING_BRUTE_FORCE_LIMIT


def solve_bin_packing(data: dict, spec: Spec) -> Result:
    first = -1 if spec.objective == bin_packing_numbers.OPTIONAL_PACKING else 0
    best = None
    for placed in itertools.product(range(first, data["n_bins"]), repeat=data["n_items"]):
        objective = check_bin_packing(data, spec, {"bin": list(placed)})
        if objective is not None and (best is None or is_better("bin_packing", spec.objective, objective, best[0])):
            best = (objective, list(placed))
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], {"bin": best[1]})


def can_solve_graph_coloring(data: dict) -> bool:
    return (data["n_colors"] + 1) ** data["n_vertices"] <= GRAPH_COLORING_BRUTE_FORCE_LIMIT


def solve_graph_coloring(data: dict, spec: Spec) -> Result:
    low = graph_coloring_numbers.UNCOLORED if graph_coloring_numbers.optional_of(spec) else 0
    best = None
    for color in itertools.product(range(low, data["n_colors"]), repeat=data["n_vertices"]):
        objective = check_graph_coloring(data, spec, {"color": list(color)})
        if objective is not None and (best is None or is_better("graph_coloring", spec.objective, objective, best[0])):
            best = (objective, list(color))
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], {"color": best[1]})


def can_solve_transportation(data: dict) -> bool:
    n = data["n_suppliers"]
    plans = math.prod(math.comb(d + n, n) for d in data["demand"])
    return plans <= TRANSPORTATION_BRUTE_FORCE_LIMIT


def solve_transportation(data: dict, spec: Spec) -> Result:
    n_suppliers, n_customers = data["n_suppliers"], data["n_customers"]
    exact = spec.objective != "max_profit"
    per_customer = [
        [
            column
            for column in itertools.product(range(d + 1), repeat=n_suppliers)
            if (sum(column) == d if exact else sum(column) <= d)
        ]
        for d in data["demand"]
    ]
    best = None
    for columns in itertools.product(*per_customer):
        solution = {"ship": [[columns[c][s] for c in range(n_customers)] for s in range(n_suppliers)]}
        objective = check_transportation(data, spec, solution)
        if objective is not None and (best is None or is_better("transportation", spec.objective, objective, best[0])):
            best = (objective, solution)
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], best[1])


def can_solve_facility_location(data: dict) -> bool:
    n_sites, n_customers = data["n_sites"], data["n_customers"]
    candidates = sum(math.comb(n_sites, k) * k**n_customers for k in range(1, n_sites + 1))
    return candidates <= FACILITY_LOCATION_BRUTE_FORCE_LIMIT


def solve_facility_location(data: dict, spec: Spec) -> Result:
    best = None
    for opened in itertools.product((0, 1), repeat=data["n_sites"]):
        sites = [s for s in range(data["n_sites"]) if opened[s]]
        for assign in itertools.product(sites, repeat=data["n_customers"]):
            solution = {"open": list(opened), "assign": list(assign)}
            objective = check_facility_location(data, spec, solution)
            if objective is not None and (
                best is None or is_better("facility_location", spec.objective, objective, best[0])
            ):
                best = (objective, solution)
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], best[1])


def can_solve_tsp(data: dict) -> bool:
    return math.factorial(data["n_cities"] - 1) <= TSP_BRUTE_FORCE_LIMIT


def solve_tsp(data: dict, spec: Spec) -> Result:
    best = None
    for rest in itertools.permutations(range(1, data["n_cities"])):
        solution = {"tour": [0, *rest]}
        objective = check_tsp(data, spec, solution)
        if objective is not None and (best is None or is_better("tsp", spec.objective, objective, best[0])):
            best = (objective, solution)
    if best is None:
        return Result(INFEASIBLE, None, None)
    return Result(OPTIMAL, best[0], best[1])


CAN_SOLVE = {
    "assignment": can_solve_assignment,
    "production_planning": can_solve_production_planning,
    "knapsack": can_solve_knapsack,
    "set_cover": can_solve_set_cover,
    "job_shop": can_solve_job_shop,
    "bin_packing": can_solve_bin_packing,
    "graph_coloring": can_solve_graph_coloring,
    "transportation": can_solve_transportation,
    "facility_location": can_solve_facility_location,
    "tsp": can_solve_tsp,
}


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
    "tsp": solve_tsp,
}
