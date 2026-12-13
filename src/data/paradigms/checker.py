"""Objective of a candidate solution, or None if it is malformed or breaks a constraint."""

import itertools
import math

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
from src.data.generate_problem_framework.problem_types import Spec

FEASIBILITY_TOLERANCE = 1e-6


def holds(shared: dict[str, object], chosen: set[int]) -> bool:
    """Whether a set of chosen choices satisfies every shared constraint."""
    if any(i in chosen and j not in chosen for i, j in shared.get("implies", [])):
        return False
    if any(i in chosen and j in chosen for i, j in shared.get("excludes", [])):
        return False
    if any(i not in chosen and j not in chosen for i, j in shared.get("either_or", [])):
        return False
    if "at_most_k" in shared and len(chosen & set(shared["at_most_k"]["group"])) > shared["at_most_k"]["k"]:
        return False
    if "at_least_k" in shared and len(chosen & set(shared["at_least_k"]["group"])) < shared["at_least_k"]["k"]:
        return False
    if "budget" in shared:
        weight = shared["budget"]["weight"]
        if sum(weight[i] for i in chosen) > shared["budget"]["limit"]:
            return False
    return True


def check_assignment(data: dict, spec: Spec, solution: dict) -> int | None:
    n_agents, n_tasks = data["n_agents"], data["n_tasks"]
    assign = solution.get("assign") if isinstance(solution, dict) else None
    if not isinstance(assign, list) or len(assign) != n_tasks:
        return None
    if not all(isinstance(a, int) and not isinstance(a, bool) and 0 <= a < n_agents for a in assign):
        return None
    tasks_of = [[t for t in range(n_tasks) if assign[t] == a] for a in range(n_agents)]
    loads = (
        [sum(data["load"][a][t] for t in tasks_of[a]) for a in range(n_agents)]
        if assignment_numbers.needs_load(spec)
        else []
    )
    if "capacity" in spec.constraints and any(loads[a] > data["capacity"][a] for a in range(n_agents)):
        return None
    if "max_tasks" in spec.constraints and any(len(tasks_of[a]) > data["max_tasks"][a] for a in range(n_agents)):
        return None
    if "min_tasks" in spec.constraints and any(len(tasks_of[a]) < data["min_tasks"][a] for a in range(n_agents)):
        return None
    if any(assign[i] == assign[j] for i, j in assignment_numbers.active(data, spec, "conflicts")):
        return None
    if any(assign[i] != assign[j] for i, j in assignment_numbers.active(data, spec, "together")):
        return None
    if any(assign[t] == a for a, t in assignment_numbers.active(data, spec, "forbidden")):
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


def check_production_planning(data: dict, spec: Spec, solution: dict) -> int | None:
    n_products, n_periods = data["n_products"], data["n_periods"]
    selling = spec.objective == "max_profit"
    if not isinstance(solution, dict) or not production_planning_numbers.is_int_grid(
        solution.get("produce"), n_products, n_periods
    ):
        return None
    produce = solution["produce"]
    if selling:
        if not production_planning_numbers.is_int_grid(solution.get("sell"), n_products, n_periods):
            return None
        outflow = solution["sell"]
        if any(outflow[p][t] > data["demand"][p][t] for p in range(n_products) for t in range(n_periods)):
            return None
    else:
        outflow = data["demand"]
    if any(sum(produce[p][t] for p in range(n_products)) > data["capacity"][t] for t in range(n_periods)):
        return None
    initial, stock = production_planning_numbers.initial_of(data, spec), []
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
    for p, q in production_planning_numbers.active(data, spec, "exclusive"):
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


def check_knapsack(data: dict, spec: Spec, solution: dict) -> int | None:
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
    if spec.objective in knapsack_numbers.TARGETED and total_value < data["target_value"]:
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


def check_set_cover(data: dict, spec: Spec, solution: dict) -> int | None:
    n_elements, n_sets = data["n_elements"], data["n_sets"]
    chosen = solution.get("chosen") if isinstance(solution, dict) else None
    if not isinstance(chosen, list) or len(chosen) != n_sets:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v in (0, 1) for v in chosen):
        return None
    picked = {s for s in range(n_sets) if chosen[s]}
    requirement = set_cover_numbers.requirement_of(data, spec)
    coverage = [0] * n_elements
    for s in picked:
        for e in data["members"][s]:
            coverage[e] += 1
    met = [coverage[e] >= requirement[e] for e in range(n_elements)]
    if spec.objective == "max_covered_weight":
        if sum(data["cost"][s] for s in picked) > data["cost_limit"]:
            return None
    elif not all(met):
        return None
    if "max_sets" in spec.constraints and len(picked) > data["max_sets"]:
        return None
    if "mandatory" in spec.constraints and not set(data["mandatory"]) <= picked:
        return None
    if "coverage_cap" in spec.constraints and any(coverage[e] > data["coverage_cap"][e] for e in range(n_elements)):
        return None
    if not holds(active_shared(data, spec.constraints), picked):
        return None
    if spec.objective == "min_cost":
        return sum(data["cost"][s] for s in picked)
    if spec.objective == "min_sets":
        return len(picked)
    if spec.objective == "max_covered_weight":
        return sum(data["element_weight"][e] for e in range(n_elements) if met[e])
    return max(coverage[e] - requirement[e] for e in range(n_elements))


def check_job_shop(data: dict, spec: Spec, solution: dict) -> int | None:
    n_jobs, operations = data["n_jobs"], data["operations"]
    start = solution.get("start") if isinstance(solution, dict) else None
    if not isinstance(start, list) or len(start) != n_jobs:
        return None
    for j in range(n_jobs):
        row = start[j]
        if not isinstance(row, list) or len(row) != len(operations[j]):
            return None
        if not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in row):
            return None
    ops = [(start[j][k], p, m) for j, job in enumerate(operations) for k, (m, p) in enumerate(job)]
    if any(s + p > data["horizon"] for s, p, _ in ops):
        return None
    for (s, p, m), (t, q, n) in itertools.combinations(ops, 2):
        if m == n and s < t + q and t < s + p:
            return None
    no_wait = "no_wait" in spec.constraints
    for j, job in enumerate(operations):
        for k in range(1, len(job)):
            ready = start[j][k - 1] + job[k - 1][1]
            if start[j][k] < ready or (no_wait and start[j][k] != ready):
                return None
    completion = [start[j][-1] + operations[j][-1][1] for j in range(n_jobs)]
    release = job_shop_numbers.release_of(data, spec)
    if any(start[j][0] < release[j] for j in range(n_jobs)):
        return None
    if "deadline" in spec.constraints and any(completion[j] > data["deadline"][j] for j in range(n_jobs)):
        return None
    if any(job_shop_numbers.fit(s, p, job_shop_numbers.windows_of(data, spec, m)) != s for s, p, m in ops):
        return None
    if any(start[b][0] < completion[a] for a, b in job_shop_numbers.precedence(data, spec)):
        return None
    if spec.objective == "min_makespan":
        return max(completion)
    if spec.objective == "min_weighted_completion":
        return sum(data["weight"][j] * completion[j] for j in range(n_jobs))
    lateness = [completion[j] - data["due"][j] for j in range(n_jobs)]
    if spec.objective == "min_total_tardiness":
        return sum(max(0, value) for value in lateness)
    return max(lateness)


def check_bin_packing(data: dict, spec: Spec, solution: dict) -> int | None:
    n_items, n_bins = data["n_items"], data["n_bins"]
    placed = solution.get("bin") if isinstance(solution, dict) else None
    if not isinstance(placed, list) or len(placed) != n_items:
        return None
    first = -1 if spec.objective == bin_packing_numbers.OPTIONAL_PACKING else 0
    if not all(isinstance(b, int) and not isinstance(b, bool) and first <= b < n_bins for b in placed):
        return None
    loads = bin_packing_numbers.loads_of(data, placed)
    if any(load > data["capacity"] for load in loads):
        return None
    if "conflicts" in spec.constraints and any(
        placed[i] >= 0 and placed[i] == placed[j] for i, j in data["conflicts"]
    ):
        return None
    if "together" in spec.constraints and any(placed[i] != placed[j] for i, j in data["together"]):
        return None
    if "max_items_per_bin" in spec.constraints and any(
        placed.count(b) > data["max_items_per_bin"] for b in range(n_bins)
    ):
        return None
    if "bin_capacity" in spec.constraints and any(loads[b] > data["bin_capacity"][b] for b in range(n_bins)):
        return None
    if "forbidden" in spec.constraints and any(placed[i] == b for i, b in data["forbidden"]):
        return None
    used = {b for b in placed if b >= 0}
    if not holds(active_shared(data, spec.constraints), used):
        return None
    if spec.objective == "min_bins":
        return len(used)
    if spec.objective == "min_cost":
        return sum(data["open_cost"][b] for b in used)
    if spec.objective == "min_max_load":
        return max(loads)
    return sum(data["value"][i] for i in range(n_items) if placed[i] >= 0)


def check_graph_coloring(data: dict, spec: Spec, solution: dict) -> int | None:
    n_vertices, n_colors = data["n_vertices"], data["n_colors"]
    color = solution.get("color") if isinstance(solution, dict) else None
    if not isinstance(color, list) or len(color) != n_vertices:
        return None
    low = graph_coloring_numbers.UNCOLORED if graph_coloring_numbers.optional_of(spec) else 0
    if not all(isinstance(c, int) and not isinstance(c, bool) and low <= c < n_colors for c in color):
        return None
    if any(color[u] != graph_coloring_numbers.UNCOLORED and color[u] == color[v] for u, v in data["edges"]):
        return None
    if any(color[v] != c for v, c in graph_coloring_numbers.active(data, spec, "precolored")):
        return None
    if any(color[v] == c for v, c in graph_coloring_numbers.active(data, spec, "forbidden")):
        return None
    sizes = [color.count(c) for c in range(n_colors)]
    if any(sizes[c] > cap for c, cap in enumerate(graph_coloring_numbers.active(data, spec, "color_capacity"))):
        return None
    if any(color[u] != color[v] for u, v in graph_coloring_numbers.active(data, spec, "same_color")):
        return None
    if any(
        graph_coloring_numbers.UNCOLORED not in (color[u], color[v]) and abs(color[u] - color[v]) < gap
        for u, v, gap in graph_coloring_numbers.active(data, spec, "separation")
    ):
        return None
    chosen = {color[v] * n_vertices + v for v in range(n_vertices) if color[v] != graph_coloring_numbers.UNCOLORED}
    if not holds(active_shared(data, spec.constraints), chosen):
        return None
    if spec.objective == "min_colors":
        return sum(1 for size in sizes if size)
    if spec.objective == "min_cost":
        return sum(data["cost"][v][color[v]] for v in range(n_vertices))
    if spec.objective == "min_max_class_size":
        return max(sizes)
    return sum(data["weight"][v] for v in range(n_vertices) if color[v] != graph_coloring_numbers.UNCOLORED)


def check_transportation(data: dict, spec: Spec, solution: dict) -> int | None:
    n_suppliers, n_customers = data["n_suppliers"], data["n_customers"]
    if not isinstance(solution, dict) or not transportation_numbers.is_int_grid(
        solution.get("ship"), n_suppliers, n_customers
    ):
        return None
    ship = solution["ship"]
    routes = list(itertools.product(range(n_suppliers), range(n_customers)))
    sent = [sum(row) for row in ship]
    received = [sum(ship[s][c] for s in range(n_suppliers)) for c in range(n_customers)]
    if any(sent[s] > data["supply"][s] for s in range(n_suppliers)):
        return None
    if spec.objective == "max_profit":
        if any(received[c] > data["demand"][c] for c in range(n_customers)):
            return None
    elif received != data["demand"]:
        return None
    used = [(s, c) for s, c in routes if ship[s][c] > 0]
    if "route_capacity" in spec.constraints and any(ship[s][c] > data["route_capacity"][s][c] for s, c in routes):
        return None
    if "min_shipment" in spec.constraints and any(ship[s][c] < data["min_shipment"] for s, c in used):
        return None
    if "max_sources" in spec.constraints and any(
        sum(ship[s][c] > 0 for s in range(n_suppliers)) > data["max_sources"][c] for c in range(n_customers)
    ):
        return None
    if any(ship[s][c] > 0 for s, c in transportation_numbers.active(data, spec, "forbidden")):
        return None
    if "min_usage" in spec.constraints and any(sent[s] < data["min_usage"][s] for s in range(n_suppliers)):
        return None
    if not holds(active_shared(data, spec.constraints), {s * n_customers + c for s, c in used}):
        return None
    if spec.objective == "min_bottleneck_cost":
        return max((data["cost"][s][c] for s, c in used), default=0)
    shipping = sum(data["cost"][s][c] * ship[s][c] for s, c in routes)
    if spec.objective == "max_profit":
        return sum(data["price"][c] * received[c] for c in range(n_customers)) - shipping
    if spec.objective == "min_cost_fixed_charge":
        return shipping + sum(data["fixed_cost"][s][c] for s, c in used)
    return shipping


def check_facility_location(data: dict, spec: Spec, solution: dict) -> int | None:
    n_sites, n_customers = data["n_sites"], data["n_customers"]
    distance = data["distance"]
    if not isinstance(solution, dict):
        return None
    opened, assign = solution.get("open"), solution.get("assign")
    if not isinstance(opened, list) or len(opened) != n_sites:
        return None
    if not isinstance(assign, list) or len(assign) != n_customers:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v in (0, 1) for v in opened):
        return None
    if not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < n_sites and opened[s] for s in assign):
        return None
    picked = {s for s in range(n_sites) if opened[s]}
    gap = [distance[assign[c]][c] for c in range(n_customers)]
    if spec.objective in facility_location_numbers.P_OBJECTIVES and len(picked) != data["p"]:
        return None
    if spec.objective == "max_covered_demand" and (
        sum(data["opening_cost"][s] for s in picked) > data["opening_budget"]
    ):
        return None
    if "capacity" in spec.constraints:
        load = [0] * n_sites
        for c in range(n_customers):
            load[assign[c]] += data["demand"][c]
        if any(load[s] > data["capacity"][s] for s in range(n_sites)):
            return None
    if "max_sites" in spec.constraints and len(picked) > data["max_sites"]:
        return None
    if "max_distance" in spec.constraints and max(gap) > data["max_distance"]:
        return None
    if any(assign[c] == s for s, c in facility_location_numbers.active(data, spec, "forbidden")):
        return None
    if not set(facility_location_numbers.active(data, spec, "must_open")) <= picked:
        return None
    if not holds(active_shared(data, spec.constraints), picked):
        return None
    if spec.objective == "p_center":
        return max(gap)
    if spec.objective == "max_covered_demand":
        return sum(data["demand"][c] for c in range(n_customers) if gap[c] <= data["coverage_radius"])
    service = sum(data["demand"][c] * gap[c] for c in range(n_customers))
    if spec.objective == "min_total_cost":
        service += sum(data["opening_cost"][s] for s in picked)
    return service


def _quantities(values: object, length: int) -> list[float] | None:
    """The list as nonnegative finite numbers of the wanted length, or None."""
    if not isinstance(values, list) or len(values) != length:
        return None
    if not all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        return None
    return None if any(v < -FEASIBILITY_TOLERANCE for v in values) else [max(float(v), 0.0) for v in values]


def _at_most(value: float, bound: float) -> bool:
    return value <= bound + FEASIBILITY_TOLERANCE * (1 + abs(bound))


def _dot(coefficients: list[float], values: list[float]) -> float:
    return sum(c * v for c, v in zip(coefficients, values, strict=True))


def check_product_mix(data: dict, spec: Spec, solution: dict) -> float | None:
    make = _quantities(solution.get("make") if isinstance(solution, dict) else None, data["n_products"])
    if make is None:
        return None
    total = sum(make)
    held = [_at_most(_dot(row, make), cap) for row, cap in zip(data["usage"], data["capacity"], strict=True)]
    if spec.objective == "min_cost":
        held.append(_at_most(data["target_revenue"], _dot(data["revenue"], make)))
    if "demand_cap" in spec.constraints:
        held += [_at_most(m, most) for m, most in zip(make, data["max_demand"], strict=True)]
    if "min_production" in spec.constraints:
        held += [_at_most(least, m) for m, least in zip(make, data["min_make"], strict=True)]
    if "share_limit" in spec.constraints:
        held += [_at_most(m, share * total) for m, share in zip(make, data["max_share"], strict=True)]
    if "ratio" in spec.constraints:
        held += [_at_most(ratio * make[q], make[p]) for p, q, ratio in data["ratios"]]
    if "min_total" in spec.constraints:
        held.append(_at_most(data["min_total"], total))
    if not all(held):
        return None
    if spec.objective == "max_output":
        return total
    return _dot(data["profit" if spec.objective == "max_profit" else "cost"], make)


def check_blending(data: dict, spec: Spec, solution: dict) -> float | None:
    amount = _quantities(solution.get("amount") if isinstance(solution, dict) else None, data["n_ingredients"])
    if amount is None:
        return None
    batch = data["batch"]
    carried = [_dot(list(column), amount) for column in zip(*data["content"], strict=True)]
    held = [_at_most(sum(amount), batch), _at_most(batch, sum(amount))]
    held += [_at_most(least * batch, c) for c, least in zip(carried, data["min_content"], strict=True)]
    if spec.objective == "max_quality":
        held.append(_at_most(_dot(data["cost"], amount), data["budget"]))
    if "max_content" in spec.constraints:
        held += [_at_most(c, most * batch) for c, most in zip(carried, data["max_content"], strict=True)]
    if "availability" in spec.constraints:
        held += [_at_most(a, stock) for a, stock in zip(amount, data["stock"], strict=True)]
    if "max_share" in spec.constraints:
        held += [_at_most(a, share * batch) for a, share in zip(amount, data["max_share"], strict=True)]
    if "min_use" in spec.constraints:
        held += [_at_most(least, a) for a, least in zip(amount, data["min_use"], strict=True)]
    if "ratio" in spec.constraints:
        held += [_at_most(ratio * amount[j], amount[i]) for i, j, ratio in data["ratios"]]
    if not all(held):
        return None
    return carried[0] if spec.objective == "max_quality" else _dot(data["cost"], amount)


def check_bulk_shipping(data: dict, spec: Spec, solution: dict) -> float | None:
    n_s, n_d = data["n_sources"], data["n_sinks"]
    raw = solution.get("flow") if isinstance(solution, dict) else None
    if not isinstance(raw, list) or len(raw) != n_s:
        return None
    flow = [_quantities(row, n_d) for row in raw]
    if any(row is None for row in flow):
        return None
    shipped = [sum(row) for row in flow]
    received = [sum(column) for column in zip(*flow, strict=True)]
    held = [_at_most(total, supply) for total, supply in zip(shipped, data["supply"], strict=True)]
    held += [_at_most(got, need) for got, need in zip(received, data["demand"], strict=True)]
    if spec.objective != "max_profit":
        held += [_at_most(need, got) for got, need in zip(received, data["demand"], strict=True)]
    if "min_usage" in spec.constraints:
        held += [_at_most(least, total) for total, least in zip(shipped, data["min_usage"], strict=True)]
    if "route_capacity" in spec.constraints:
        held += [_at_most(flow[s][d], data["route_capacity"][s][d]) for s in range(n_s) for d in range(n_d)]
    if "source_share" in spec.constraints:
        share = data["max_source_share"]
        held += [_at_most(flow[s][d], share * data["demand"][d]) for s in range(n_s) for d in range(n_d)]
    if "sink_ratio" in spec.constraints:
        held += [_at_most(ratio * flow[s][b], flow[s][a]) for s, a, b, ratio in data["ratios"]]
    if not all(held):
        return None
    if spec.objective == "min_max_source_load":
        return max(shipped)
    margin = [
        [
            data["price"][d] - data["cost"][s][d] if spec.objective == "max_profit" else data["cost"][s][d]
            for d in range(n_d)
        ]
        for s in range(n_s)
    ]
    return sum(_dot(margin[s], flow[s]) for s in range(n_s))


def check_tsp(data: dict, spec: Spec, solution: dict) -> int | None:
    n = data["n_cities"]
    tour = solution.get("tour") if isinstance(solution, dict) else None
    if not isinstance(tour, list) or not all(isinstance(c, int) and not isinstance(c, bool) for c in tour):
        return None
    if sorted(tour) != list(range(n)) or tour[0] != 0:
        return None
    legs = [(tour[k], tour[(k + 1) % n]) for k in range(n)]
    position = {city: k for k, city in enumerate(tour)}
    if "forbidden" in spec.constraints and set(legs) & {tuple(pair) for pair in data["forbidden"]}:
        return None
    if "precedence" in spec.constraints and any(position[a] > position[b] for a, b in data["precedence"]):
        return None
    if "must_follow" in spec.constraints and not {tuple(pair) for pair in data["must_follow"]} <= set(legs):
        return None
    costs = [data["cost"][i][j] for i, j in legs]
    return sum(costs) if spec.objective == "min_cost" else max(costs)


def check_network_flow(data: dict, spec: Spec, solution: dict) -> int | None:
    n, capacity = data["n_nodes"], data["capacity"]
    flow = solution.get("flow") if isinstance(solution, dict) else None
    if (
        not isinstance(flow, list)
        or len(flow) != n
        or not all(isinstance(row, list) and len(row) == n for row in flow)
    ):
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for row in flow for v in row):
        return None
    if any(not 0 <= flow[i][j] <= capacity[i][j] for i in range(n) for j in range(n)):
        return None
    net = [sum(flow[i]) - sum(flow[j][i] for j in range(n)) for i in range(n)]
    inflow = [sum(flow[j][i] for j in range(n)) for i in range(n)]
    used = [v for row in flow for v in row if v > 0]
    if "node_capacity" in spec.constraints and any(inflow[i] > data["node_capacity"][i] for i in range(n)):
        return None
    if "min_shipment" in spec.constraints and any(v < data["min_shipment"] for v in used):
        return None
    if "max_arcs" in spec.constraints and len(used) > data["max_arcs"]:
        return None
    if spec.objective == "max_flow":
        ends = (data["source"], data["sink"])
        if any(net[i] != 0 for i in range(n) if i not in ends):
            return None
        return net[data["source"]]
    if net != data["supply"]:
        return None
    return sum(data["cost"][i][j] * flow[i][j] for i in range(n) for j in range(n))


def check_diet(data: dict, spec: Spec, solution: dict) -> int | None:
    n, m, content = data["n_foods"], data["n_nutrients"], data["content"]
    servings = solution.get("servings") if isinstance(solution, dict) else None
    if not isinstance(servings, list) or len(servings) != n:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in servings):
        return None
    totals = [sum(content[f][k] * servings[f] for f in range(n)) for k in range(m)]
    if any(totals[k] < data["requirement"][k] for k in range(m)):
        return None
    if "max_servings" in spec.constraints and any(servings[f] > data["max_servings"][f] for f in range(n)):
        return None
    if "nutrient_cap" in spec.constraints and any(totals[k] > data["nutrient_cap"][k] for k in range(m)):
        return None
    if "min_variety" in spec.constraints and sum(v > 0 for v in servings) < data["min_variety"]:
        return None
    if "exclusive" in spec.constraints and any(servings[a] and servings[b] for a, b in data["exclusive"]):
        return None
    if "total_servings" in spec.constraints and sum(servings) > data["serving_limit"]:
        return None
    spent = sum(data["cost"][f] * servings[f] for f in range(n))
    if spec.objective == "max_nutrient":
        return totals[0] if spent <= data["budget"] else None
    return spent if spec.objective == "min_cost" else sum(servings)


def check_aircraft_landing(data: dict, spec: Spec, solution: dict) -> int | None:
    n, target = data["n_planes"], data["target"]
    times = solution.get("landing") if isinstance(solution, dict) else None
    if not isinstance(times, list) or len(times) != n:
        return None
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in times):
        return None
    if any(not data["earliest"][p] <= times[p] <= data["latest"][p] for p in range(n)):
        return None
    pairs = list(itertools.combinations(range(n), 2))
    if "separation" in spec.constraints:
        for a, b in pairs:
            first, second = (a, b) if times[a] < times[b] else (b, a)
            if times[second] - times[first] < data["separation"][first][second]:
                return None
    if "fixed_order" in spec.constraints and any(times[p] >= times[p + 1] for p in range(n - 1)):
        return None
    if "precedence" in spec.constraints and any(times[a] >= times[b] for a, b in data["precedence"]):
        return None
    if "max_late" in spec.constraints and sum(times[p] > target[p] for p in range(n)) > data["max_late"]:
        return None
    if "max_delay" in spec.constraints and any(times[p] - target[p] > data["max_delay"] for p in range(n)):
        return None
    if spec.objective == "max_min_gap":
        return min(abs(times[a] - times[b]) for a, b in pairs)
    if spec.objective == "min_makespan":
        return max(times)
    return sum(
        data["early_penalty"][p] * max(target[p] - times[p], 0)
        + data["late_penalty"][p] * max(times[p] - target[p], 0)
        for p in range(n)
    )


def check_facility_dispersion(data: dict, spec: Spec, solution: dict) -> int | None:
    n, distance = data["n_sites"], data["distance"]
    selected = solution.get("selected") if isinstance(solution, dict) else None
    if not isinstance(selected, list) or not all(isinstance(s, int) and not isinstance(s, bool) for s in selected):
        return None
    if len(set(selected)) != len(selected) or len(selected) != data["p"] or not all(0 <= s < n for s in selected):
        return None
    chosen = set(selected)
    pairs = list(itertools.combinations(sorted(chosen), 2))
    if "forbidden_pairs" in spec.constraints and any({a, b} <= chosen for a, b in data["forbidden_pairs"]):
        return None
    if "must_open" in spec.constraints and not set(data["must_open"]) <= chosen:
        return None
    if "site_budget" in spec.constraints and sum(data["cost"][s] for s in chosen) > data["budget"]:
        return None
    if "min_distance" in spec.constraints and any(distance[a][b] < data["min_distance"] for a, b in pairs):
        return None
    if "region_cap" in spec.constraints:
        regions = [data["region"][s] for s in chosen]
        if any(regions.count(r) > data["region_cap"] for r in regions):
            return None
    if spec.objective == "max_min":
        return min(distance[a][b] for a, b in pairs)
    return sum(distance[a][b] for a, b in pairs)


def check_flow_shop(data: dict, spec: Spec, solution: dict) -> int | None:
    n, m, processing = data["n_jobs"], data["n_machines"], data["processing"]
    start = solution.get("start") if isinstance(solution, dict) else None
    if not isinstance(start, list) or len(start) != n or not all(isinstance(r, list) and len(r) == m for r in start):
        return None
    if not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for row in start for t in row):
        return None
    end = [[start[j][k] + processing[j][k] for k in range(m)] for j in range(n)]
    for j in range(n):
        for k in range(m - 1):
            if start[j][k + 1] < end[j][k] or ("no_wait" in spec.constraints and start[j][k + 1] != end[j][k]):
                return None
    for a, b in itertools.combinations(range(n), 2):
        if any(start[a][k] < end[b][k] and start[b][k] < end[a][k] for k in range(m)):
            return None
        if "permutation" in spec.constraints and len({start[a][k] < start[b][k] for k in range(m)}) > 1:
            return None
    if "release" in spec.constraints and any(start[j][0] < data["release"][j] for j in range(n)):
        return None
    if "deadline" in spec.constraints and any(end[j][-1] > data["deadline"][j] for j in range(n)):
        return None
    precedence = data.get("precedence", []) if "precedence" in spec.constraints else []
    if any(start[b][k] < end[a][k] for a, b in precedence for k in range(m)):
        return None
    completion = [end[j][-1] for j in range(n)]
    if spec.objective == "min_makespan":
        return max(completion)
    if spec.objective == "min_total_completion":
        return sum(completion)
    return sum(max(completion[j] - data["due"][j], 0) for j in range(n))


def check_unit_commitment(data: dict, spec: Spec, solution: dict) -> int | None:
    n, horizon = data["n_units"], data["n_periods"]
    output = solution.get("output") if isinstance(solution, dict) else None
    if not isinstance(output, list) or len(output) != n:
        return None
    if not all(isinstance(row, list) and len(row) == horizon for row in output):
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for row in output for v in row):
        return None
    on = [[v > 0 for v in row] for row in output]
    for u in range(n):
        if any(v != 0 and not data["min_output"][u] <= v <= data["max_output"][u] for v in output[u]):
            return None
    if any(sum(output[u][t] for u in range(n)) < data["demand"][t] for t in range(horizon)):
        return None
    starts = [[t for t in range(horizon) if on[u][t] and (t == 0 or not on[u][t - 1])] for u in range(n)]
    if "reserve" in spec.constraints:
        for t in range(horizon):
            online = sum(data["max_output"][u] for u in range(n) if on[u][t])
            if online < data["demand"][t] + data["reserve"][t]:
                return None
    if "ramp" in spec.constraints:
        for u in range(n):
            previous = [0, *output[u][:-1]]
            if any(abs(output[u][t] - previous[t]) > data["ramp"][u] for t in range(horizon)):
                return None
    if "must_run" in spec.constraints and not all(all(on[u]) for u in data["must_run"]):
        return None
    if spec.objective == "min_startups":
        return sum(map(len, starts))
    if spec.objective == "min_units_on":
        return sum(map(sum, on))
    return sum(
        data["fixed_cost"][u] * sum(on[u])
        + data["unit_cost"][u] * sum(output[u])
        + data["startup_cost"][u] * len(starts[u])
        for u in range(n)
    )


def check_cutting_stock(data: dict, spec: Spec, solution: dict) -> int | None:
    n, length = data["n_items"], data["length"]
    rolls = solution.get("rolls") if isinstance(solution, dict) else None
    if not isinstance(rolls, list) or not all(isinstance(r, dict) for r in rolls):
        return None
    stocks = [r.get("stock") for r in rolls]
    cuts = [r.get("cuts") for r in rolls]
    if not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < data["n_stocks"] for s in stocks):
        return None
    if not all(isinstance(c, list) and len(c) == n for c in cuts):
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for c in cuts for v in c):
        return None
    if any(
        sum(v * length[i] for i, v in enumerate(c)) > data["stock_length"][s]
        for s, c in zip(stocks, cuts, strict=True)
    ):
        return None
    if [sum(c[i] for c in cuts) for i in range(n)] != data["demand"]:
        return None
    if "piece_limit" in spec.constraints and any(sum(c) > data["piece_limit"] for c in cuts):
        return None
    if "stock_limit" in spec.constraints and any(stocks.count(s) > data["stock_limit"][s] for s in set(stocks)):
        return None
    if "incompatible" in spec.constraints and any(c[a] and c[b] for c in cuts for a, b in data["incompatible"]):
        return None
    if "max_types" in spec.constraints and any(sum(v > 0 for v in c) > data["max_types"] for c in cuts):
        return None
    if spec.objective == "min_rolls":
        return len(rolls)
    if spec.objective == "min_cost":
        return sum(data["stock_cost"][s] for s in stocks)
    return sum(data["stock_length"][s] for s in stocks) - sum(
        d * size for d, size in zip(data["demand"], length, strict=True)
    )


CHECKERS = {
    "product_mix": check_product_mix,
    "blending": check_blending,
    "bulk_shipping": check_bulk_shipping,
    "assignment": check_assignment,
    "production_planning": check_production_planning,
    "knapsack": check_knapsack,
    "set_cover": check_set_cover,
    "job_shop": check_job_shop,
    "bin_packing": check_bin_packing,
    "graph_coloring": check_graph_coloring,
    "transportation": check_transportation,
    "facility_location": check_facility_location,
    "tsp": check_tsp,
    "network_flow": check_network_flow,
    "diet": check_diet,
    "aircraft_landing": check_aircraft_landing,
    "facility_dispersion": check_facility_dispersion,
    "flow_shop": check_flow_shop,
    "unit_commitment": check_unit_commitment,
    "cutting_stock": check_cutting_stock,
}
