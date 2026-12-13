"""Exact optimum of an instance from each family's reference CP model (CP-SAT)."""

import itertools
from collections.abc import Callable

import numpy as np
from ortools.sat.python import cp_model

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
from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

TIME_LIMIT_SECONDS = 10.0


def add_cp_constraints(
    model: cp_model.CpModel, shared: dict[str, object], choice: Callable[[int], cp_model.IntVar]
) -> None:
    """CP-SAT constraints for each shared constraint, over the Boolean choice variables."""
    for i, j in shared.get("implies", []):
        model.AddImplication(choice(i), choice(j))
    for i, j in shared.get("excludes", []):
        model.AddBoolOr([choice(i).Not(), choice(j).Not()])
    for i, j in shared.get("either_or", []):
        model.AddBoolOr([choice(i), choice(j)])
    if "at_most_k" in shared:
        model.Add(sum(choice(i) for i in shared["at_most_k"]["group"]) <= shared["at_most_k"]["k"])
    if "at_least_k" in shared:
        model.Add(sum(choice(i) for i in shared["at_least_k"]["group"]) >= shared["at_least_k"]["k"])
    if "budget" in shared:
        weight = shared["budget"]["weight"]
        model.Add(sum(weight[i] * choice(i) for i in range(len(weight))) <= shared["budget"]["limit"])


def solve_assignment(data: dict, spec: Spec) -> Result:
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
    for i, j in assignment_numbers.active(data, spec, "conflicts"):
        model.Add(agent[i] != agent[j])
    for i, j in assignment_numbers.active(data, spec, "together"):
        model.Add(agent[i] == agent[j])
    for a, t in assignment_numbers.active(data, spec, "forbidden"):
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


def solve_production_planning(data: dict, spec: Spec) -> Result:
    n_products, n_periods = data["n_products"], data["n_periods"]
    selling = spec.objective == "max_profit"
    initial = production_planning_numbers.initial_of(data, spec)
    model = cp_model.CpModel()
    make = [
        [model.NewIntVar(0, data["capacity"][t], f"make_{p}_{t}") for t in range(n_periods)] for p in range(n_products)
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
        for p, q in production_planning_numbers.active(data, spec, "exclusive"):
            model.AddBoolOr([setup[p][t].Not(), setup[q][t].Not()])
        if "max_setups" in spec.constraints:
            model.Add(sum(setup[p][t] for p in range(n_products)) <= data["max_setups"])
    if "end_stock" in spec.constraints:
        for p in range(n_products):
            model.Add(stock[p][-1] >= data["end_stock"][p])
    add_cp_constraints(model, active_shared(data, spec.constraints), lambda i: setup[i // n_periods][i % n_periods])
    cells = list(itertools.product(range(n_products), range(n_periods)))
    if spec.objective in production_planning_numbers.COSTED:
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


def solve_knapsack(data: dict, spec: Spec) -> Result:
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
    if spec.objective in knapsack_numbers.TARGETED:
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


def solve_set_cover(data: dict, spec: Spec) -> Result:
    n_elements, n_sets = data["n_elements"], data["n_sets"]
    requirement = set_cover_numbers.requirement_of(data, spec)
    model = cp_model.CpModel()
    chosen = [model.NewBoolVar(f"chosen_{s}") for s in range(n_sets)]
    coverage = []
    for e in range(n_elements):
        sets_of = [chosen[s] for s in range(n_sets) if e in data["members"][s]]
        count = model.NewIntVar(0, len(sets_of), f"coverage_{e}")
        model.Add(count == sum(sets_of))
        coverage.append(count)
    if spec.objective == "max_covered_weight":
        covered = [model.NewBoolVar(f"covered_{e}") for e in range(n_elements)]
        for e in range(n_elements):
            model.Add(coverage[e] >= requirement[e]).OnlyEnforceIf(covered[e])
            model.Add(coverage[e] < requirement[e]).OnlyEnforceIf(covered[e].Not())
        model.Add(sum(data["cost"][s] * chosen[s] for s in range(n_sets)) <= data["cost_limit"])
        model.Maximize(sum(data["element_weight"][e] * covered[e] for e in range(n_elements)))
    else:
        for e in range(n_elements):
            model.Add(coverage[e] >= requirement[e])
        if spec.objective == "min_cost":
            model.Minimize(sum(data["cost"][s] * chosen[s] for s in range(n_sets)))
        elif spec.objective == "min_sets":
            model.Minimize(sum(chosen))
        else:
            overload = [model.NewIntVar(0, n_sets, f"overload_{e}") for e in range(n_elements)]
            for e in range(n_elements):
                model.Add(overload[e] == coverage[e] - requirement[e])
            peak = model.NewIntVar(0, n_sets, "peak")
            model.AddMaxEquality(peak, overload)
            model.Minimize(peak)
    if "max_sets" in spec.constraints:
        model.Add(sum(chosen) <= data["max_sets"])
    for s in data["mandatory"] if "mandatory" in spec.constraints else []:
        model.Add(chosen[s] == 1)
    if "coverage_cap" in spec.constraints:
        for e in range(n_elements):
            model.Add(coverage[e] <= data["coverage_cap"][e])
    add_cp_constraints(model, active_shared(data, spec.constraints), lambda i: chosen[i])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"set_cover CP ended with status {solver.StatusName(status)}")
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), {"chosen": [int(solver.Value(v)) for v in chosen]})


def solve_job_shop(data: dict, spec: Spec) -> Result:
    n_jobs, horizon = data["n_jobs"], data["horizon"]
    model = cp_model.CpModel()
    release = job_shop_numbers.release_of(data, spec)
    start, interval, by_machine = [], {}, [[] for _ in range(data["n_machines"])]
    for j, job in enumerate(data["operations"]):
        row = []
        for k, (m, p) in enumerate(job):
            s = model.NewIntVar(0, horizon, f"start_{j}_{k}")
            model.Add(s + p <= horizon)
            if k == 0:
                model.Add(s >= release[j])
            interval[j, k] = model.NewIntervalVar(s, p, s + p, f"op_{j}_{k}")
            by_machine[m].append(interval[j, k])
            row.append(s)
        start.append(row)
    flat = [s for row in start for s in row]
    index = {(j, k): i for i, (j, k, _, _) in enumerate(job_shop_numbers.operations_of(data))}
    for u, v, w in job_shop_numbers.job_edges(data, spec, index):
        model.Add(flat[v] >= flat[u] + w)
    for m in range(data["n_machines"]):
        fixed = [
            model.NewIntervalVar(b, e - b, e, f"off_{m}_{b}") for b, e in job_shop_numbers.windows_of(data, spec, m)
        ]
        model.AddNoOverlap(by_machine[m] + fixed)
    completion = [start[j][-1] + job[-1][1] for j, job in enumerate(data["operations"])]
    if "deadline" in spec.constraints:
        for j in range(n_jobs):
            model.Add(completion[j] <= data["deadline"][j])
    if spec.objective == "min_weighted_completion":
        model.Minimize(sum(data["weight"][j] * completion[j] for j in range(n_jobs)))
    elif spec.objective == "min_total_tardiness":
        tardiness = [model.NewIntVar(0, horizon, f"tardiness_{j}") for j in range(n_jobs)]
        for j in range(n_jobs):
            model.AddMaxEquality(tardiness[j], [0, completion[j] - data["due"][j]])
        model.Minimize(sum(tardiness))
    else:
        due = data["due"] if spec.objective == "min_max_lateness" else [0] * n_jobs
        peak = model.NewIntVar(-max(due), horizon, "peak")
        model.AddMaxEquality(peak, [completion[j] - due[j] for j in range(n_jobs)])
        model.Minimize(peak)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"job_shop CP ended with status {solver.StatusName(status)}")
    solution = {"start": [[int(solver.Value(s)) for s in row] for row in start]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_bin_packing(data: dict, spec: Spec) -> Result:
    n_items, n_bins, sizes = data["n_items"], data["n_bins"], data["size"]
    model = cp_model.CpModel()
    x = [[model.NewBoolVar(f"x_{i}_{b}") for b in range(n_bins)] for i in range(n_items)]
    used = [model.NewBoolVar(f"used_{b}") for b in range(n_bins)]
    loads = [model.NewIntVar(0, data["capacity"], f"load_{b}") for b in range(n_bins)]
    for i in range(n_items):
        if spec.objective == bin_packing_numbers.OPTIONAL_PACKING:
            model.AddAtMostOne(x[i])
        else:
            model.AddExactlyOne(x[i])
    for b in range(n_bins):
        column = [x[i][b] for i in range(n_items)]
        model.Add(loads[b] == sum(sizes[i] * x[i][b] for i in range(n_items)))
        model.AddMaxEquality(used[b], column)
        if "max_items_per_bin" in spec.constraints:
            model.Add(sum(column) <= data["max_items_per_bin"])
        if "bin_capacity" in spec.constraints:
            model.Add(loads[b] <= data["bin_capacity"][b])
        for i, j in data["conflicts"] if "conflicts" in spec.constraints else []:
            model.AddBoolOr([x[i][b].Not(), x[j][b].Not()])
        for i, j in data["together"] if "together" in spec.constraints else []:
            model.Add(x[i][b] == x[j][b])
    for i, b in data["forbidden"] if "forbidden" in spec.constraints else []:
        model.Add(x[i][b] == 0)
    if spec.objective == "min_bins":
        model.Minimize(sum(used))
    elif spec.objective == "min_cost":
        model.Minimize(sum(data["open_cost"][b] * used[b] for b in range(n_bins)))
    elif spec.objective == "min_max_load":
        peak = model.NewIntVar(0, data["capacity"], "peak")
        model.AddMaxEquality(peak, loads)
        model.Minimize(peak)
    else:
        model.Maximize(sum(data["value"][i] * x[i][b] for i in range(n_items) for b in range(n_bins)))
    add_cp_constraints(model, active_shared(data, spec.constraints), lambda b: used[b])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"bin_packing CP ended with status {solver.StatusName(status)}")
    placed = [next((b for b in range(n_bins) if solver.Value(x[i][b])), -1) for i in range(n_items)]
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), {"bin": placed})


def solve_graph_coloring(data: dict, spec: Spec) -> Result:
    n_vertices, n_colors = data["n_vertices"], data["n_colors"]
    optional = graph_coloring_numbers.optional_of(spec)
    model = cp_model.CpModel()
    low = graph_coloring_numbers.UNCOLORED if optional else 0
    color = [model.NewIntVar(low, n_colors - 1, f"color_{v}") for v in range(n_vertices)]
    chosen = [[model.NewBoolVar(f"x_{v}_{c}") for c in range(n_colors)] for v in range(n_vertices)]
    colored = [model.NewBoolVar(f"colored_{v}") for v in range(n_vertices)]
    for v in range(n_vertices):
        for c in range(n_colors):
            model.Add(color[v] == c).OnlyEnforceIf(chosen[v][c])
            model.Add(color[v] != c).OnlyEnforceIf(chosen[v][c].Not())
        model.Add(sum(chosen[v]) == colored[v])
        model.Add(color[v] >= 0).OnlyEnforceIf(colored[v])
        model.Add(color[v] == graph_coloring_numbers.UNCOLORED).OnlyEnforceIf(colored[v].Not())
        if not optional:
            model.Add(colored[v] == 1)
    for u, v in data["edges"]:
        model.Add(color[u] != color[v]).OnlyEnforceIf([colored[u], colored[v]])
    for v, c in graph_coloring_numbers.active(data, spec, "precolored"):
        model.Add(color[v] == c)
    for v, c in graph_coloring_numbers.active(data, spec, "forbidden"):
        model.Add(color[v] != c)
    sizes = [sum(chosen[v][c] for v in range(n_vertices)) for c in range(n_colors)]
    for c, cap in enumerate(graph_coloring_numbers.active(data, spec, "color_capacity")):
        model.Add(sizes[c] <= cap)
    for u, v in graph_coloring_numbers.active(data, spec, "same_color"):
        model.Add(color[u] == color[v])
    for index, (u, v, gap) in enumerate(graph_coloring_numbers.active(data, spec, "separation")):
        distance = model.NewIntVar(0, n_colors + 1, f"distance_{index}")
        model.AddAbsEquality(distance, color[u] - color[v])
        model.Add(distance >= gap).OnlyEnforceIf([colored[u], colored[v]])
    if spec.objective == "min_colors":
        used = [model.NewBoolVar(f"used_{c}") for c in range(n_colors)]
        for c in range(n_colors):
            model.AddMaxEquality(used[c], [chosen[v][c] for v in range(n_vertices)])
        model.Minimize(sum(used))
    elif spec.objective == "min_cost":
        model.Minimize(sum(data["cost"][v][c] * chosen[v][c] for v in range(n_vertices) for c in range(n_colors)))
    elif spec.objective == "min_max_class_size":
        peak = model.NewIntVar(0, n_vertices, "peak")
        for c in range(n_colors):
            model.Add(sizes[c] <= peak)
        model.Minimize(peak)
    else:
        model.Maximize(sum(data["weight"][v] * colored[v] for v in range(n_vertices)))
    shared = active_shared(data, spec.constraints)
    add_cp_constraints(model, shared, lambda i: chosen[i % n_vertices][i // n_vertices])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"graph_coloring CP ended with status {solver.StatusName(status)}")
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), {"color": [int(solver.Value(v)) for v in color]})


def solve_transportation(data: dict, spec: Spec) -> Result:
    n_suppliers, n_customers = data["n_suppliers"], data["n_customers"]
    routes = list(itertools.product(range(n_suppliers), range(n_customers)))
    model = cp_model.CpModel()
    ship = [
        [
            model.NewIntVar(0, transportation_numbers.route_bound(data, spec, s, c), f"ship_{s}_{c}")
            for c in range(n_customers)
        ]
        for s in range(n_suppliers)
    ]
    use = [[model.NewBoolVar(f"use_{s}_{c}") for c in range(n_customers)] for s in range(n_suppliers)]
    lot = data["min_shipment"] if "min_shipment" in spec.constraints else 1
    for s, c in routes:
        model.Add(ship[s][c] >= lot).OnlyEnforceIf(use[s][c])
        model.Add(ship[s][c] == 0).OnlyEnforceIf(use[s][c].Not())
    for s in range(n_suppliers):
        model.Add(sum(ship[s]) <= data["supply"][s])
        if "min_usage" in spec.constraints:
            model.Add(sum(ship[s]) >= data["min_usage"][s])
    for c in range(n_customers):
        received = sum(ship[s][c] for s in range(n_suppliers))
        if spec.objective == "max_profit":
            model.Add(received <= data["demand"][c])
        else:
            model.Add(received == data["demand"][c])
        if "max_sources" in spec.constraints:
            model.Add(sum(use[s][c] for s in range(n_suppliers)) <= data["max_sources"][c])
    add_cp_constraints(model, active_shared(data, spec.constraints), lambda i: use[i // n_customers][i % n_customers])
    shipping = sum(data["cost"][s][c] * ship[s][c] for s, c in routes)
    if spec.objective == "min_cost":
        model.Minimize(shipping)
    elif spec.objective == "min_cost_fixed_charge":
        model.Minimize(shipping + sum(data["fixed_cost"][s][c] * use[s][c] for s, c in routes))
    elif spec.objective == "max_profit":
        model.Maximize(sum(data["price"][c] * ship[s][c] for s, c in routes) - shipping)
    else:
        peak = model.NewIntVar(0, int(np.max(data["cost"])), "peak")
        for s, c in routes:
            model.Add(peak >= data["cost"][s][c]).OnlyEnforceIf(use[s][c])
        model.Minimize(peak)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"transportation CP ended with status {solver.StatusName(status)}")
    solution = {"ship": [[int(solver.Value(v)) for v in row] for row in ship]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_facility_location(data: dict, spec: Spec) -> Result:
    n_sites, n_customers = data["n_sites"], data["n_customers"]
    distance = data["distance"]
    model = cp_model.CpModel()
    opened = [model.NewBoolVar(f"open_{s}") for s in range(n_sites)]
    site = [model.NewIntVar(0, n_sites - 1, f"site_{c}") for c in range(n_customers)]
    serves = [[model.NewBoolVar(f"x_{s}_{c}") for c in range(n_customers)] for s in range(n_sites)]
    gap = []
    for c in range(n_customers):
        for s in range(n_sites):
            model.Add(site[c] == s).OnlyEnforceIf(serves[s][c])
            model.Add(site[c] != s).OnlyEnforceIf(serves[s][c].Not())
            model.AddImplication(serves[s][c], opened[s])
        column = [distance[s][c] for s in range(n_sites)]
        value = model.NewIntVar(min(column), max(column), f"distance_{c}")
        model.AddElement(site[c], column, value)
        gap.append(value)
    if spec.objective in facility_location_numbers.P_OBJECTIVES:
        model.Add(sum(opened) == data["p"])
    if spec.objective in ("min_total_cost", "p_median"):
        service = sum(data["demand"][c] * gap[c] for c in range(n_customers))
        if spec.objective == "min_total_cost":
            service += sum(data["opening_cost"][s] * opened[s] for s in range(n_sites))
        model.Minimize(service)
    elif spec.objective == "p_center":
        peak = model.NewIntVar(0, int(np.max(distance)), "peak")
        model.AddMaxEquality(peak, gap)
        model.Minimize(peak)
    else:
        covered = [model.NewBoolVar(f"covered_{c}") for c in range(n_customers)]
        for c in range(n_customers):
            model.Add(gap[c] <= data["coverage_radius"]).OnlyEnforceIf(covered[c])
            model.Add(gap[c] > data["coverage_radius"]).OnlyEnforceIf(covered[c].Not())
        model.Add(sum(data["opening_cost"][s] * opened[s] for s in range(n_sites)) <= data["opening_budget"])
        model.Maximize(sum(data["demand"][c] * covered[c] for c in range(n_customers)))
    if "capacity" in spec.constraints:
        for s in range(n_sites):
            model.Add(sum(data["demand"][c] * serves[s][c] for c in range(n_customers)) <= data["capacity"][s])
    if "max_sites" in spec.constraints:
        model.Add(sum(opened) <= data["max_sites"])
    if "max_distance" in spec.constraints:
        for c in range(n_customers):
            model.Add(gap[c] <= data["max_distance"])
    for s, c in facility_location_numbers.active(data, spec, "forbidden"):
        model.Add(site[c] != s)
    for s in facility_location_numbers.active(data, spec, "must_open"):
        model.Add(opened[s] == 1)
    add_cp_constraints(model, active_shared(data, spec.constraints), lambda i: opened[i])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"facility_location CP ended with status {solver.StatusName(status)}")
    solution = {"open": [int(solver.Value(v)) for v in opened], "assign": [int(solver.Value(v)) for v in site]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_tsp(data: dict, spec: Spec) -> Result:
    n, cost = data["n_cities"], data["cost"]
    model = cp_model.CpModel()
    arc = {(i, j): model.NewBoolVar(f"arc_{i}_{j}") for i in range(n) for j in range(n) if i != j}
    model.AddCircuit([(i, j, literal) for (i, j), literal in arc.items()])
    position = [model.NewIntVar(0, n - 1, f"position_{c}") for c in range(n)]
    model.Add(position[0] == 0)
    for (i, j), literal in arc.items():
        if j != 0:
            model.Add(position[j] == position[i] + 1).OnlyEnforceIf(literal)
    if "forbidden" in spec.constraints:
        for i, j in data["forbidden"]:
            model.Add(arc[i, j] == 0)
    if "precedence" in spec.constraints:
        for a, b in data["precedence"]:
            model.Add(position[a] < position[b])
    if "must_follow" in spec.constraints:
        for i, j in data["must_follow"]:
            model.Add(arc[i, j] == 1)
    if spec.objective == "min_cost":
        model.Minimize(sum(cost[i][j] * literal for (i, j), literal in arc.items()))
    else:
        longest = model.NewIntVar(0, max(map(max, cost)), "longest")
        for (i, j), literal in arc.items():
            model.Add(longest >= cost[i][j]).OnlyEnforceIf(literal)
        model.Minimize(longest)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"tsp CP ended with status {solver.StatusName(status)}")
    tour = sorted(range(n), key=lambda c: solver.Value(position[c]))
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), {"tour": tour})


def solve_network_flow(data: dict, spec: Spec) -> Result:
    n, capacity = data["n_nodes"], data["capacity"]
    model = cp_model.CpModel()
    flow = [[model.NewIntVar(0, capacity[i][j], f"flow_{i}_{j}") for j in range(n)] for i in range(n)]
    used = [[model.NewBoolVar(f"used_{i}_{j}") for j in range(n)] for i in range(n)]
    for i, j in itertools.product(range(n), repeat=2):
        model.Add(flow[i][j] <= capacity[i][j] * used[i][j])
        if "min_shipment" in spec.constraints:
            model.Add(flow[i][j] >= data["min_shipment"] * used[i][j])
    net = [sum(flow[i]) - sum(flow[j][i] for j in range(n)) for i in range(n)]
    if spec.objective == "max_flow":
        for i in range(n):
            if i not in (data["source"], data["sink"]):
                model.Add(net[i] == 0)
        model.Maximize(net[data["source"]])
    else:
        for i in range(n):
            model.Add(net[i] == data["supply"][i])
        model.Minimize(sum(data["cost"][i][j] * flow[i][j] for i in range(n) for j in range(n)))
    if "node_capacity" in spec.constraints:
        for i in range(n):
            model.Add(sum(flow[j][i] for j in range(n)) <= data["node_capacity"][i])
    if "max_arcs" in spec.constraints:
        model.Add(sum(v for row in used for v in row) <= data["max_arcs"])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    # The default LP relaxation cannot bound max flow with min shipments; level 2 proves it in milliseconds.
    solver.parameters.linearization_level = 2
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"network_flow CP ended with status {solver.StatusName(status)}")
    solution = {"flow": [[int(solver.Value(v)) for v in row] for row in flow]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_diet(data: dict, spec: Spec) -> Result:
    n, m, content = data["n_foods"], data["n_nutrients"], data["content"]
    model = cp_model.CpModel()
    bounds = [diet_numbers.serving_bound(data, spec, f) for f in range(n)]
    servings = [model.NewIntVar(0, bounds[f], f"servings_{f}") for f in range(n)]
    eaten = [model.NewBoolVar(f"eaten_{f}") for f in range(n)]
    for f in range(n):
        model.Add(servings[f] >= 1).OnlyEnforceIf(eaten[f])
        model.Add(servings[f] == 0).OnlyEnforceIf(eaten[f].Not())
    totals = [sum(content[f][k] * servings[f] for f in range(n)) for k in range(m)]
    for k in range(m):
        model.Add(totals[k] >= data["requirement"][k])
    if "max_servings" in spec.constraints:
        for f in range(n):
            model.Add(servings[f] <= data["max_servings"][f])
    if "nutrient_cap" in spec.constraints:
        for k in range(m):
            model.Add(totals[k] <= data["nutrient_cap"][k])
    if "min_variety" in spec.constraints:
        model.Add(sum(eaten) >= data["min_variety"])
    if "exclusive" in spec.constraints:
        for a, b in data["exclusive"]:
            model.AddBoolOr([eaten[a].Not(), eaten[b].Not()])
    if "total_servings" in spec.constraints:
        model.Add(sum(servings) <= data["serving_limit"])
    spent = sum(data["cost"][f] * servings[f] for f in range(n))
    if spec.objective == "max_nutrient":
        model.Add(spent <= data["budget"])
        model.Maximize(totals[0])
    else:
        model.Minimize(spent if spec.objective == "min_cost" else sum(servings))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"diet CP ended with status {solver.StatusName(status)}")
    solution = {"servings": [int(solver.Value(v)) for v in servings]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_aircraft_landing(data: dict, spec: Spec) -> Result:
    n, target = data["n_planes"], data["target"]
    model = cp_model.CpModel()
    times = [model.NewIntVar(data["earliest"][p], data["latest"][p], f"landing_{p}") for p in range(n)]
    span = aircraft_landing_numbers.horizon(data)
    gap = model.NewIntVar(0, span, "gap")
    ordered = "separation" in spec.constraints or spec.objective == "max_min_gap"
    for a, b in itertools.combinations(range(n), 2) if ordered else ():
        before = model.NewBoolVar(f"before_{a}_{b}")
        first_gap = data["separation"][a][b] if "separation" in spec.constraints else 0
        second_gap = data["separation"][b][a] if "separation" in spec.constraints else 0
        model.Add(times[b] >= times[a] + first_gap).OnlyEnforceIf(before)
        model.Add(times[a] >= times[b] + second_gap).OnlyEnforceIf(before.Not())
        if spec.objective == "max_min_gap":
            model.Add(times[b] - times[a] >= gap).OnlyEnforceIf(before)
            model.Add(times[a] - times[b] >= gap).OnlyEnforceIf(before.Not())
    if "fixed_order" in spec.constraints:
        for p in range(n - 1):
            model.Add(times[p + 1] >= times[p] + 1)
    if "precedence" in spec.constraints:
        for a, b in data["precedence"]:
            model.Add(times[b] >= times[a] + 1)
    late = [model.NewBoolVar(f"late_{p}") for p in range(n)]
    for p in range(n):
        model.Add(times[p] <= target[p]).OnlyEnforceIf(late[p].Not())
    if "max_late" in spec.constraints:
        model.Add(sum(late) <= data["max_late"])
    if "max_delay" in spec.constraints:
        for p in range(n):
            model.Add(times[p] - target[p] <= data["max_delay"])
    if spec.objective == "max_min_gap":
        model.Maximize(gap)
    elif spec.objective == "min_makespan":
        makespan = model.NewIntVar(0, max(data["latest"]), "makespan")
        model.AddMaxEquality(makespan, times)
        model.Minimize(makespan)
    else:
        early = [model.NewIntVar(0, span, f"early_{p}") for p in range(n)]
        tardy = [model.NewIntVar(0, span, f"tardy_{p}") for p in range(n)]
        for p in range(n):
            model.Add(early[p] >= target[p] - times[p])
            model.Add(tardy[p] >= times[p] - target[p])
        model.Minimize(sum(data["early_penalty"][p] * early[p] + data["late_penalty"][p] * tardy[p] for p in range(n)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"aircraft_landing CP ended with status {solver.StatusName(status)}")
    solution = {"landing": [int(solver.Value(t)) for t in times]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_facility_dispersion(data: dict, spec: Spec) -> Result:
    n, distance = data["n_sites"], data["distance"]
    pairs = list(itertools.combinations(range(n), 2))
    model = cp_model.CpModel()
    open_ = [model.NewBoolVar(f"open_{s}") for s in range(n)]
    model.Add(sum(open_) == data["p"])
    if "forbidden_pairs" in spec.constraints:
        for a, b in data["forbidden_pairs"]:
            model.AddBoolOr([open_[a].Not(), open_[b].Not()])
    if "must_open" in spec.constraints:
        for s in data["must_open"]:
            model.Add(open_[s] == 1)
    if "site_budget" in spec.constraints:
        model.Add(sum(data["cost"][s] * open_[s] for s in range(n)) <= data["budget"])
    if "min_distance" in spec.constraints:
        for a, b in pairs:
            if distance[a][b] < data["min_distance"]:
                model.AddBoolOr([open_[a].Not(), open_[b].Not()])
    if "region_cap" in spec.constraints:
        for r in set(data["region"]):
            model.Add(sum(open_[s] for s in range(n) if data["region"][s] == r) <= data["region_cap"])
    if spec.objective == "max_min":
        nearest = model.NewIntVar(0, max(max(row) for row in distance), "nearest")
        for a, b in pairs:
            model.Add(nearest <= distance[a][b]).OnlyEnforceIf([open_[a], open_[b]])
        model.Maximize(nearest)
    else:
        both = {pair: model.NewBoolVar(f"both_{pair[0]}_{pair[1]}") for pair in pairs}
        for (a, b), flag in both.items():
            model.AddImplication(flag, open_[a])
            model.AddImplication(flag, open_[b])
        model.Maximize(sum(distance[a][b] * flag for (a, b), flag in both.items()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"facility_dispersion CP ended with status {solver.StatusName(status)}")
    solution = {"selected": [s for s in range(n) if solver.Value(open_[s])]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_flow_shop(data: dict, spec: Spec) -> Result:
    n, m, processing = data["n_jobs"], data["n_machines"], data["processing"]
    span = flow_shop_numbers.horizon(data)
    model = cp_model.CpModel()
    start = [[model.NewIntVar(0, span, f"start_{j}_{k}") for k in range(m)] for j in range(n)]
    end = [[start[j][k] + processing[j][k] for k in range(m)] for j in range(n)]
    for k in range(m):
        model.AddNoOverlap(
            [model.NewIntervalVar(start[j][k], processing[j][k], end[j][k], f"op_{j}_{k}") for j in range(n)]
        )
    for j in range(n):
        for k in range(m - 1):
            if "no_wait" in spec.constraints:
                model.Add(start[j][k + 1] == end[j][k])
            else:
                model.Add(start[j][k + 1] >= end[j][k])
    if "permutation" in spec.constraints:
        for a, b in itertools.combinations(range(n), 2):
            first = model.NewBoolVar(f"first_{a}_{b}")
            for k in range(m):
                model.Add(start[b][k] >= end[a][k]).OnlyEnforceIf(first)
                model.Add(start[a][k] >= end[b][k]).OnlyEnforceIf(first.Not())
    if "release" in spec.constraints:
        for j in range(n):
            model.Add(start[j][0] >= data["release"][j])
    if "deadline" in spec.constraints:
        for j in range(n):
            model.Add(end[j][-1] <= data["deadline"][j])
    if "precedence" in spec.constraints:
        for a, b in data["precedence"]:
            for k in range(m):
                model.Add(start[b][k] >= end[a][k])
    completion = [end[j][-1] for j in range(n)]
    if spec.objective == "min_makespan":
        makespan = model.NewIntVar(0, span, "makespan")
        for c in completion:
            model.Add(makespan >= c)
        model.Minimize(makespan)
    elif spec.objective == "min_total_completion":
        model.Minimize(sum(completion))
    else:
        tardy = [model.NewIntVar(0, span, f"tardy_{j}") for j in range(n)]
        for j in range(n):
            model.Add(tardy[j] >= completion[j] - data["due"][j])
        model.Minimize(sum(tardy))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"flow_shop CP ended with status {solver.StatusName(status)}")
    solution = {"start": [[int(solver.Value(v)) for v in row] for row in start]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_unit_commitment(data: dict, spec: Spec) -> Result:
    n, horizon = data["n_units"], data["n_periods"]
    units, periods = range(n), range(horizon)
    model = cp_model.CpModel()
    on = [[model.NewBoolVar(f"on_{u}_{t}") for t in periods] for u in units]
    start = [[model.NewBoolVar(f"start_{u}_{t}") for t in periods] for u in units]
    output = [[model.NewIntVar(0, data["max_output"][u], f"output_{u}_{t}") for t in periods] for u in units]
    for u, t in itertools.product(units, periods):
        model.Add(output[u][t] >= data["min_output"][u] * on[u][t])
        model.Add(output[u][t] <= data["max_output"][u] * on[u][t])
        model.Add(start[u][t] >= on[u][t] - (on[u][t - 1] if t else 0))
    for t in periods:
        model.Add(sum(output[u][t] for u in units) >= data["demand"][t])
    if "reserve" in spec.constraints:
        for t in periods:
            model.Add(sum(data["max_output"][u] * on[u][t] for u in units) >= data["demand"][t] + data["reserve"][t])
    if "ramp" in spec.constraints:
        for u, t in itertools.product(units, periods):
            change = output[u][t] - (output[u][t - 1] if t else 0)
            model.Add(change <= data["ramp"][u])
            model.Add(change >= -data["ramp"][u])
    if "must_run" in spec.constraints:
        for u, t in itertools.product(data["must_run"], periods):
            model.Add(on[u][t] == 1)
    if spec.objective == "min_startups":
        model.Minimize(sum(v for row in start for v in row))
    elif spec.objective == "min_units_on":
        model.Minimize(sum(v for row in on for v in row))
    else:
        model.Minimize(
            sum(
                data["fixed_cost"][u] * on[u][t]
                + data["unit_cost"][u] * output[u][t]
                + data["startup_cost"][u] * start[u][t]
                for u, t in itertools.product(units, periods)
            )
        )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"unit_commitment CP ended with status {solver.StatusName(status)}")
    solution = {"output": [[int(solver.Value(v)) for v in row] for row in output]}
    return Result(OPTIMAL, int(round(solver.ObjectiveValue())), solution)


def solve_cutting_stock(data: dict, spec: Spec) -> Result:
    n, length, demand = data["n_items"], data["length"], data["demand"]
    rolls = [(s, k) for s in range(data["n_stocks"]) for k in range(cutting_stock_numbers.roll_bound(data))]
    model = cp_model.CpModel()
    used = {r: model.NewBoolVar(f"used_{r[0]}_{r[1]}") for r in rolls}
    cut = {r: [model.NewIntVar(0, demand[i], f"cut_{r[0]}_{r[1]}_{i}") for i in range(n)] for r in rolls}
    holds = {r: [model.NewBoolVar(f"holds_{r[0]}_{r[1]}_{i}") for i in range(n)] for r in rolls}
    for (s, k), pieces in cut.items():
        model.Add(sum(length[i] * pieces[i] for i in range(n)) <= data["stock_length"][s] * used[s, k])
        for i in range(n):
            model.Add(pieces[i] <= demand[i] * holds[s, k][i])
            model.Add(pieces[i] >= holds[s, k][i])
        if k:
            model.AddImplication(used[s, k], used[s, k - 1])
    for i in range(n):
        model.Add(sum(cut[r][i] for r in rolls) == demand[i])
    if "piece_limit" in spec.constraints:
        for r in rolls:
            model.Add(sum(cut[r]) <= data["piece_limit"])
    if "stock_limit" in spec.constraints:
        for s in range(data["n_stocks"]):
            model.Add(sum(used[r] for r in rolls if r[0] == s) <= data["stock_limit"][s])
    if "incompatible" in spec.constraints:
        for r in rolls:
            for a, b in data["incompatible"]:
                model.AddBoolOr([holds[r][a].Not(), holds[r][b].Not()])
    if "max_types" in spec.constraints:
        for r in rolls:
            model.Add(sum(holds[r]) <= data["max_types"])
    weight = {
        "min_rolls": [1] * data["n_stocks"],
        "min_cost": data.get("stock_cost"),
        "min_waste": data["stock_length"],
    }
    model.Minimize(sum(weight[spec.objective][r[0]] * used[r] for r in rolls))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SECONDS
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != cp_model.OPTIMAL:
        raise TimeoutError(f"cutting_stock CP ended with status {solver.StatusName(status)}")
    chosen = [{"stock": r[0], "cuts": [int(solver.Value(v)) for v in cut[r]]} for r in rolls if solver.Value(used[r])]
    objective = int(round(solver.ObjectiveValue()))
    if spec.objective == "min_waste":
        objective -= sum(d * size for d, size in zip(demand, length, strict=True))
    return Result(OPTIMAL, objective, {"rolls": chosen})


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
    "network_flow": solve_network_flow,
    "diet": solve_diet,
    "aircraft_landing": solve_aircraft_landing,
    "facility_dispersion": solve_facility_dispersion,
    "flow_shop": solve_flow_shop,
    "unit_commitment": solve_unit_commitment,
    "cutting_stock": solve_cutting_stock,
}
