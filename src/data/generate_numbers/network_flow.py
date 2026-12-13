"""Random instance data for the network flow family: a capacitated directed network and a planted feasible flow."""

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

BREAKABLE = ("node_capacity", "max_arcs")


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    return {"n_nodes": int(rng.integers(4, 7)) if tiny else int(rng.integers(6, 11))}


def _planted_flow(rng: np.random.Generator, capacity: np.ndarray) -> np.ndarray:
    """Integer flow along a few random walks, each within the capacity still free on its arcs."""
    n = len(capacity)
    flow = np.zeros((n, n), dtype=int)
    for _ in range(int(rng.integers(2, n + 1))):
        node, path = int(rng.integers(0, n)), []
        visited = {node}
        for _ in range(int(rng.integers(1, 4))):
            options = [j for j in range(n) if capacity[node][j] - flow[node][j] > 0 and j not in visited]
            if not options:
                break
            nxt = int(rng.choice(options))
            path.append((node, nxt))
            visited.add(nxt)
            node = nxt
        if path:
            room = min(capacity[i][j] - flow[i][j] for i, j in path)
            amount = int(rng.integers(1, room + 1))
            for i, j in path:
                flow[i][j] += amount
    return flow


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n = size["n_nodes"]
    arcs = rng.random((n, n)) < rng.uniform(0.4, 0.75)
    np.fill_diagonal(arcs, False)
    capacity = np.where(arcs, rng.integers(2, 31, (n, n)), 0)
    data: dict = {"n_nodes": n, "capacity": capacity.tolist()}
    if spec.objective == "max_flow":
        data["source"], data["sink"] = 0, n - 1
        used = capacity > 0
        inflow = capacity.sum(axis=0)
        if "node_capacity" in spec.constraints:
            data["node_capacity"] = [int(rng.integers(inflow[i] // 3, inflow[i] + 1)) for i in range(n)]
        if "min_shipment" in spec.constraints:
            data["min_shipment"] = int(rng.integers(2, 8))
        if "max_arcs" in spec.constraints:
            data["max_arcs"] = int(rng.integers(2, max(3, int(used.sum()) // 2 + 1)))
        return data
    flow = _planted_flow(rng, capacity)
    while not flow.any():
        flow = _planted_flow(rng, capacity)
    used = flow > 0
    data["cost"] = np.where(arcs, rng.integers(1, 21, (n, n)), 0).tolist()
    data["supply"] = (flow.sum(axis=1) - flow.sum(axis=0)).tolist()
    inflow = flow.sum(axis=0)
    if "node_capacity" in spec.constraints:
        data["node_capacity"] = [int(inflow[i] + rng.integers(0, 6)) for i in range(n)]
    if "min_shipment" in spec.constraints:
        data["min_shipment"] = max(1, int(flow[used].min()) - int(rng.integers(0, 2)))
    if "max_arcs" in spec.constraints:
        data["max_arcs"] = int(used.sum()) + int(rng.integers(0, 3))
    if not feasible:
        _break(rng, data, spec)
    return data


def supports_infeasible(spec: Spec) -> bool:
    return spec.objective == "min_cost_flow" and any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    needy = [i for i, s in enumerate(data["supply"]) if s < 0]
    if mechanism == "node_capacity":
        node = int(rng.choice(needy))
        data["node_capacity"][node] = -data["supply"][node] - 1
    else:
        data["max_arcs"] = len(needy) - 1
