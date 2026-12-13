"""Second reference model for the continuous families, written independently of the MILP one and solved by GLOP."""

from collections.abc import Callable

from ortools.linear_solver import pywraplp

from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL

TIME_LIMIT_MILLISECONDS = 10_000


def _solver() -> pywraplp.Solver:
    solver = pywraplp.Solver.CreateSolver("GLOP")
    solver.SetTimeLimit(TIME_LIMIT_MILLISECONDS)
    return solver


def _finish(solver: pywraplp.Solver, solution: Callable[[], dict]) -> Result:
    status = solver.Solve()
    if status == pywraplp.Solver.INFEASIBLE:
        return Result(INFEASIBLE, None, None)
    if status != pywraplp.Solver.OPTIMAL:
        raise TimeoutError(f"GLOP ended with status {status}")
    return Result(OPTIMAL, solver.Objective().Value(), solution())


def solve_product_mix(data: dict, spec: Spec) -> Result:
    solver = _solver()
    products = range(data["n_products"])
    make = [solver.NumVar(0, solver.infinity(), f"make{p}") for p in products]
    total = solver.Sum(make)
    for usage, capacity in zip(data["usage"], data["capacity"], strict=True):
        solver.Add(solver.Sum(usage[p] * make[p] for p in products) <= capacity)
    if "demand_cap" in spec.constraints:
        for p in products:
            solver.Add(make[p] <= data["max_demand"][p])
    if "min_production" in spec.constraints:
        for p in products:
            solver.Add(make[p] >= data["min_make"][p])
    if "share_limit" in spec.constraints:
        for p in products:
            solver.Add(make[p] <= data["max_share"][p] * total)
    if "ratio" in spec.constraints:
        for p, q, ratio in data["ratios"]:
            solver.Add(make[p] >= ratio * make[q])
    if "min_total" in spec.constraints:
        solver.Add(total >= data["min_total"])
    if spec.objective == "max_profit":
        solver.Maximize(solver.Sum(data["profit"][p] * make[p] for p in products))
    elif spec.objective == "max_output":
        solver.Maximize(total)
    else:
        solver.Add(solver.Sum(data["revenue"][p] * make[p] for p in products) >= data["target_revenue"])
        solver.Minimize(solver.Sum(data["cost"][p] * make[p] for p in products))
    return _finish(solver, lambda: {"make": [v.solution_value() for v in make]})


def solve_blending(data: dict, spec: Spec) -> Result:
    solver = _solver()
    items, batch = range(data["n_ingredients"]), data["batch"]
    amount = [solver.NumVar(0, solver.infinity(), f"amount{i}") for i in items]
    carried = [solver.Sum(data["content"][i][q] * amount[i] for i in items) for q in range(data["n_qualities"])]
    spend = solver.Sum(data["cost"][i] * amount[i] for i in items)
    solver.Add(solver.Sum(amount) == batch)
    for q, content in enumerate(carried):
        solver.Add(content >= data["min_content"][q] * batch)
        if "max_content" in spec.constraints:
            solver.Add(content <= data["max_content"][q] * batch)
    for i in items:
        if "availability" in spec.constraints:
            solver.Add(amount[i] <= data["stock"][i])
        if "max_share" in spec.constraints:
            solver.Add(amount[i] <= data["max_share"][i] * batch)
        if "min_use" in spec.constraints:
            solver.Add(amount[i] >= data["min_use"][i])
    if "ratio" in spec.constraints:
        for i, j, ratio in data["ratios"]:
            solver.Add(amount[i] >= ratio * amount[j])
    if spec.objective == "max_quality":
        solver.Add(spend <= data["budget"])
        solver.Maximize(carried[0])
    else:
        solver.Minimize(spend)
    return _finish(solver, lambda: {"amount": [v.solution_value() for v in amount]})


def solve_bulk_shipping(data: dict, spec: Spec) -> Result:
    solver = _solver()
    sources, sinks = range(data["n_sources"]), range(data["n_sinks"])
    capped = "route_capacity" in spec.constraints
    flow = [
        [solver.NumVar(0, data["route_capacity"][s][d] if capped else solver.infinity(), f"f{s}_{d}") for d in sinks]
        for s in sources
    ]
    for s in sources:
        shipped = solver.Sum(flow[s])
        solver.Add(shipped <= data["supply"][s])
        if "min_usage" in spec.constraints:
            solver.Add(shipped >= data["min_usage"][s])
    for d in sinks:
        received = solver.Sum(flow[s][d] for s in sources)
        if spec.objective == "max_profit":
            solver.Add(received <= data["demand"][d])
        else:
            solver.Add(received == data["demand"][d])
        if "source_share" in spec.constraints:
            for s in sources:
                solver.Add(flow[s][d] <= data["max_source_share"] * data["demand"][d])
    if "sink_ratio" in spec.constraints:
        for s, a, b, ratio in data["ratios"]:
            solver.Add(flow[s][a] >= ratio * flow[s][b])
    if spec.objective == "min_max_source_load":
        largest = solver.NumVar(0, solver.infinity(), "largest")
        for s in sources:
            solver.Add(solver.Sum(flow[s]) <= largest)
        solver.Minimize(largest)
    elif spec.objective == "min_cost":
        solver.Minimize(solver.Sum(data["cost"][s][d] * flow[s][d] for s in sources for d in sinks))
    else:
        solver.Maximize(
            solver.Sum((data["price"][d] - data["cost"][s][d]) * flow[s][d] for s in sources for d in sinks)
        )
    return _finish(solver, lambda: {"flow": [[v.solution_value() for v in row] for row in flow]})


SOLVERS = {
    "product_mix": solve_product_mix,
    "blending": solve_blending,
    "bulk_shipping": solve_bulk_shipping,
}
