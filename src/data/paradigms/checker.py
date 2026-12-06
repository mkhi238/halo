"""Objective of a candidate solution, or None if it is malformed or breaks a constraint."""

import itertools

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


CHECKERS = {
    "assignment": check_assignment,
    "production_planning": check_production_planning,
    "knapsack": check_knapsack,
    "set_cover": check_set_cover,
    "job_shop": check_job_shop,
    "bin_packing": check_bin_packing,
    "graph_coloring": check_graph_coloring,
    "transportation": check_transportation,
    "facility_location": check_facility_location,
}
