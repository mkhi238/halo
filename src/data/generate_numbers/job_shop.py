"""Random instance data for the job_shop family."""

import itertools

import numpy as np

from src.data.generate_problem_framework.problem_types import Spec

IDLE_RATE = 0.3


BREAKABLE = ("release", "deadline", "unavailable", "precedence")


def operations_of(data: dict) -> list[tuple[int, int, int, int]]:
    return [(j, k, m, p) for j, job in enumerate(data["operations"]) for k, (m, p) in enumerate(job)]


def windows_of(data: dict, spec: Spec, machine: int) -> list[list[int]]:
    return data["unavailable"][machine] if "unavailable" in spec.constraints else []


def release_of(data: dict, spec: Spec) -> list[int]:
    return data["release"] if "release" in spec.constraints else [0] * data["n_jobs"]


def precedence(data: dict, spec: Spec) -> list[list[int]]:
    return data["precedence"] if "precedence" in spec.constraints else []


def fit(start: int, duration: int, blocked: list) -> int:
    """Earliest time at or after start at which [time, time + duration) overlaps no blocked [begin, end)."""
    moved = True
    while moved:
        moved = False
        for begin, end in blocked:
            if start < end and start + duration > begin:
                start, moved = end, True
    return start


def job_edges(data: dict, spec: Spec, index: dict) -> list[tuple[int, int, int]]:
    """Edges (u, v, w) meaning start[v] >= start[u] + w, from job order, no_wait and precedence."""
    edges = []
    for j, job in enumerate(data["operations"]):
        for k in range(1, len(job)):
            edges.append((index[j, k - 1], index[j, k], job[k - 1][1]))
            if "no_wait" in spec.constraints:
                edges.append((index[j, k], index[j, k - 1], -job[k - 1][1]))
    for a, b in precedence(data, spec):
        last = len(data["operations"][a]) - 1
        edges.append((index[a, last], index[b, 0], data["operations"][a][last][1]))
    return edges


def sample_size(rng: np.random.Generator, tiny: bool) -> dict:
    if tiny:
        n_machines = int(rng.integers(2, 4))
        return {"n_jobs": 3 if n_machines == 3 else int(rng.integers(3, 5)), "n_machines": n_machines, "max_p": 4}
    return {"n_jobs": int(rng.integers(4, 7)), "n_machines": int(rng.integers(3, 5)), "max_p": 9}


def sample(rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
    n_jobs, n_machines, max_p = size["n_jobs"], size["n_machines"], size["max_p"]
    lowest = 1 if n_machines <= 3 else 2
    operations = []
    for _ in range(n_jobs):
        route = rng.permutation(n_machines)[: int(rng.integers(lowest, n_machines + 1))]
        operations.append([[int(m), int(rng.integers(1, max_p + 1))] for m in route])
    data: dict = {"n_jobs": n_jobs, "n_machines": n_machines, "operations": operations}
    before = tuple(int(j) for j in rng.choice(n_jobs, size=2, replace=False))
    start = _plant(rng, data, spec, before)
    finish = [start[j][-1] + operations[j][-1][1] for j in range(n_jobs)]
    makespan = max(finish)
    data["horizon"] = makespan + int(rng.integers(0, max_p + 1))
    if spec.objective == "min_weighted_completion":
        data["weight"] = rng.integers(1, 6, n_jobs).tolist()
    if spec.objective in ("min_total_tardiness", "min_max_lateness"):
        data["due"] = [max(1, c + int(rng.integers(-max_p, 3))) for c in finish]
    if "release" in spec.constraints:
        data["release"] = [max(0, start[j][0] - int(rng.integers(0, 3))) for j in range(n_jobs)]
    if "deadline" in spec.constraints:
        data["deadline"] = [c + int(rng.integers(0, 3)) for c in finish]
    if "unavailable" in spec.constraints:
        data["unavailable"] = _plant_windows(rng, data, start)
    if "precedence" in spec.constraints:
        after = [[a, b] for a in range(n_jobs) for b in range(n_jobs) if a != b and finish[a] <= start[b][0]]
        extra = [pair for pair in after if tuple(pair) != before]
        count = int(rng.integers(0, min(len(extra), n_jobs // 2) + 1))
        picked = [extra[int(i)] for i in rng.choice(len(extra), size=count, replace=False)] if count else []
        data["precedence"] = sorted([list(before), *picked])
    if not feasible:
        _break(rng, data, spec)
    return data


def _plant(rng: np.random.Generator, data: dict, spec: Spec, before: tuple[int, int]) -> list[list[int]]:
    # Job `before[1]` starts only after job `before[0]` finishes, so a precedence pair always holds.
    operations, n_jobs = data["operations"], data["n_jobs"]
    busy: list[list[tuple[int, int]]] = [[] for _ in range(data["n_machines"])]
    start: list[list[int]] = [[] for _ in range(n_jobs)]
    finish = [0] * n_jobs

    def idle() -> int:
        return int(rng.integers(1, 3)) if rng.random() < IDLE_RATE else 0

    if "no_wait" in spec.constraints:
        order = [int(j) for j in rng.permutation(n_jobs) if j != before[1]]
        order.insert(order.index(before[0]) + 1 + int(rng.integers(0, n_jobs - order.index(before[0]) - 1)), before[1])
        for j in order:
            offsets = list(itertools.accumulate((p for _, p in operations[j]), initial=0))
            s = (finish[before[0]] if j == before[1] else 0) + idle()
            while any(fit(s + offsets[k], p, busy[m]) != s + offsets[k] for k, (m, p) in enumerate(operations[j])):
                s += 1
            for k, (m, p) in enumerate(operations[j]):
                busy[m].append((s + offsets[k], s + offsets[k] + p))
                start[j].append(s + offsets[k])
            finish[j] = s + offsets[-1]
        return start
    tokens = [int(j) for j in rng.permutation([j for j in range(n_jobs) for _ in operations[j]])]
    first_tokens = [t for t in tokens if t != before[1]]
    cut = max(i for i, t in enumerate(first_tokens) if t == before[0]) + 1
    tail = first_tokens[cut:] + [before[1]] * len(operations[before[1]])
    tokens = first_tokens[:cut] + [int(t) for t in rng.permutation(tail)]
    for j in tokens:
        k = len(start[j])
        m, p = operations[j][k]
        ready = finish[j] if k else (finish[before[0]] if j == before[1] else 0)
        s = fit(ready + idle(), p, busy[m])
        busy[m].append((s, s + p))
        start[j].append(s)
        finish[j] = s + p
    return start


def _plant_windows(rng: np.random.Generator, data: dict, start: list[list[int]]) -> list[list[list[int]]]:
    busy: list[list[tuple[int, int]]] = [[] for _ in range(data["n_machines"])]
    for j, job in enumerate(data["operations"]):
        for k, (m, p) in enumerate(job):
            busy[m].append((start[j][k], start[j][k] + p))
    windows = []
    for m in range(data["n_machines"]):
        edges = [0, *(t for interval in sorted(busy[m]) for t in interval), data["horizon"]]
        gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2) if edges[i + 1] > edges[i]]
        count = min(len(gaps), int(rng.integers(0, 3)))
        picked = sorted(gaps[int(i)] for i in rng.choice(len(gaps), size=count, replace=False)) if count else []
        machine = []
        for begin, end in picked:
            low = int(rng.integers(begin, end))
            machine.append([low, int(rng.integers(low + 1, end + 1))])
        windows.append(machine)
    return windows


def supports_infeasible(spec: Spec) -> bool:
    return any(c in spec.constraints for c in BREAKABLE)


def _break(rng: np.random.Generator, data: dict, spec: Spec) -> None:
    mechanism = rng.choice([c for c in BREAKABLE if c in spec.constraints])
    job = int(rng.integers(0, data["n_jobs"]))
    work = sum(p for _, p in data["operations"][job])
    if mechanism == "release":
        data["release"][job] = data["horizon"] - work + 1
    elif mechanism == "deadline":
        data["deadline"][job] = release_of(data, spec)[job] + work - 1
    elif mechanism == "unavailable":
        data["unavailable"][data["operations"][job][0][0]] = [[0, data["horizon"]]]
    else:
        a, b = data["precedence"][int(rng.integers(0, len(data["precedence"])))]
        data["precedence"] = sorted([*data["precedence"], [b, a]])
