"""Weighted set multi-cover: choose sets that cover every element enough times, under own and shared constraints.

Solution format: {"chosen": [1 if set s is chosen else 0, for sets 0 to n_sets - 1]}.
"""

import itertools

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
BRUTE_FORCE_LIMIT = 4096
MEMBERSHIP_RATE = 0.3
OWN_CONSTRAINTS = ("multi_cover", "max_sets", "mandatory", "coverage_cap")
COVER_BREAKABLE = ("multi_cover", "max_sets", "coverage_cap")


def _requirement(data: dict, spec: Spec) -> list[int]:
    return data["requirement"] if "multi_cover" in spec.constraints else [1] * data["n_elements"]


def _breakable(spec: Spec) -> tuple[str, ...]:
    return ("mandatory",) if spec.objective == "max_covered_weight" else COVER_BREAKABLE


class SetCoverFamily(FamilyBase):
    name = "set_cover"
    objectives = ("min_cost", "min_sets", "max_covered_weight", "min_max_overload")
    maximized = frozenset({"max_covered_weight"})
    constraints = OWN_CONSTRAINTS + SHARED_CONSTRAINTS
    settings = (
        "fire stations covering city districts",
        "cell towers covering neighborhoods",
        "nurses with certifications covering required skills on a shift",
        "security cameras covering hallway segments",
        "suppliers covering a bill of materials",
        "courses covering degree requirements",
        "test cases covering code branches",
        "vendors covering conference services",
        "air patrol routes covering coastline zones",
        "volunteers covering festival tasks",
        "satellite passes covering ground targets",
        "warehouses covering delivery regions",
    )
    objective_text = {
        "min_cost": "Minimize the total cost: the sum of cost[s] over the chosen sets s, with every element covered as required.",
        "min_sets": "Minimize the number of chosen sets, with every element covered as required.",
        "max_covered_weight": "Maximize the sum of element_weight[e] over the elements e that are covered as required, subject to the sum of cost[s] over the chosen sets being at most cost_limit; elements need not all be covered.",
        "min_max_overload": "Minimize the largest overload, where the overload of element e is the number of chosen sets containing it minus its required count, with every element covered as required.",
    }
    constraint_text = {
        "multi_cover": "Element e is covered as required only when at least requirement[e] chosen sets contain it; without this constraint the required count of every element is 1.",
        "max_sets": "At most max_sets sets may be chosen.",
        "mandatory": "Every set listed in mandatory must be chosen.",
        "coverage_cap": "Element e may be contained in at most coverage_cap[e] chosen sets.",
    }
    field_text = {
        "n_elements": "n_elements is the number of elements, indexed 0 to n_elements - 1.",
        "n_sets": "n_sets is the number of sets, indexed 0 to n_sets - 1; each set is chosen or not.",
        "members": "members[s] is the sorted list of elements that set s contains.",
        "cost": "cost[s] is the cost of choosing set s.",
        "element_weight": "element_weight[e] is the weight earned when element e is covered as required.",
        "cost_limit": "cost_limit is the most the chosen sets may cost in total.",
        "requirement": "requirement[e] is the number of chosen sets that must contain element e.",
        "max_sets": "max_sets is the most sets that may be chosen.",
        "mandatory": "mandatory is a list of set indices.",
        "coverage_cap": "coverage_cap[e] is the most chosen sets that may contain element e.",
    }
    choice_text = "choice index i stands for choosing set i"
    solution_text = 'return the solution as {"chosen": [1 if the set is chosen else 0, for sets 0 to n_sets - 1]}'

    def sample_size(self, rng: np.random.Generator, tiny: bool) -> dict:
        if tiny:
            return {"n_elements": int(rng.integers(5, 11)), "n_sets": int(rng.integers(8, 13))}
        return {"n_elements": int(rng.integers(10, 21)), "n_sets": int(rng.integers(15, 26))}

    def sample(self, rng: np.random.Generator, spec: Spec, size: dict, feasible: bool) -> dict:
        n_elements, n_sets = size["n_elements"], size["n_sets"]
        need = rng.integers(1, 3, n_elements) if "multi_cover" in spec.constraints else np.ones(n_elements, dtype=int)
        pool = rng.choice(n_sets, size=int(rng.integers(2, n_sets)), replace=False)
        contains = rng.random((n_sets, n_elements)) < MEMBERSHIP_RATE
        for e in range(n_elements):
            contains[rng.choice(pool, size=need[e], replace=False), e] = True
        for s in np.flatnonzero(~contains.any(axis=1)):
            contains[s, rng.integers(0, n_elements)] = True
        planted = list(pool)
        for s in pool:
            rest = [r for r in planted if r != s]
            if (contains[rest].sum(axis=0) >= need).all():
                planted = rest
        if spec.objective == "max_covered_weight" and len(planted) > 1:
            planted = planted[: int(rng.integers(1, len(planted)))]
        planted = sorted(int(s) for s in planted)
        covered = contains[planted].sum(axis=0)
        data: dict = {
            "n_elements": n_elements,
            "n_sets": n_sets,
            "members": [np.flatnonzero(row).tolist() for row in contains],
        }
        if spec.objective in ("min_cost", "max_covered_weight"):
            data["cost"] = rng.integers(1, 30, n_sets).tolist()
        if spec.objective == "max_covered_weight":
            data["element_weight"] = rng.integers(1, 20, n_elements).tolist()
            spent = sum(data["cost"][s] for s in planted)
            data["cost_limit"] = spent + int(rng.integers(0, spent // 5 + 2))
        if "multi_cover" in spec.constraints:
            data["requirement"] = need.tolist()
        if "max_sets" in spec.constraints:
            data["max_sets"] = len(planted) + int(rng.integers(0, 2))
        if "mandatory" in spec.constraints:
            count = int(rng.integers(1, max(1, len(planted) // 2) + 1))
            data["mandatory"] = sorted(int(s) for s in rng.choice(planted, size=count, replace=False))
        if "coverage_cap" in spec.constraints:
            data["coverage_cap"] = [int(c + rng.integers(0, 2)) for c in covered]
        shared_kinds = tuple(c for c in spec.constraints if c in SHARED_CONSTRAINTS)
        if shared_kinds:
            data["shared"] = sample_shared(rng, shared_kinds, n_sets, set(planted))
        if not feasible:
            self._break(rng, data, spec)
        return data

    def supports_infeasible(self, spec: Spec) -> bool:
        return any(c in spec.constraints for c in _breakable(spec))

    def _break(self, rng: np.random.Generator, data: dict, spec: Spec) -> None:
        mechanism = rng.choice([c for c in _breakable(spec) if c in spec.constraints])
        element = int(rng.integers(0, data["n_elements"]))
        requirement = _requirement(data, spec)
        if mechanism == "mandatory":
            dearest = sorted(range(data["n_sets"]), key=lambda s: data["cost"][s], reverse=True)
            prefix = itertools.accumulate(data["cost"][s] for s in dearest)
            count = next((k for k, total in enumerate(prefix, 1) if total > data["cost_limit"]), None)
            if count is None:
                data["cost_limit"] = sum(data["cost"]) - 1
                count = data["n_sets"]
            data["mandatory"] = sorted(dearest[:count])
        elif mechanism == "multi_cover":
            data["requirement"][element] = sum(element in m for m in data["members"]) + 1
        elif mechanism == "max_sets":
            data["max_sets"] = max(requirement) - 1
        else:
            data["coverage_cap"][element] = requirement[element] - 1

    def solve_milp(self, data: dict, spec: Spec) -> Result:
        n_elements, n_sets = data["n_elements"], data["n_sets"]
        requirement = _requirement(data, spec)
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
        objective = -result.fun if spec.objective in self.maximized else result.fun
        return Result(OPTIMAL, int(round(objective)), {"chosen": [int(v) for v in np.rint(result.x[:n_sets])]})

    def solve_cp(self, data: dict, spec: Spec) -> Result:
        n_elements, n_sets = data["n_elements"], data["n_sets"]
        requirement = _requirement(data, spec)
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

    def can_brute_force(self, data: dict) -> bool:
        return 2 ** data["n_sets"] <= BRUTE_FORCE_LIMIT

    def solve_brute_force(self, data: dict, spec: Spec) -> Result:
        best = None
        for chosen in itertools.product((0, 1), repeat=data["n_sets"]):
            objective = self.check(data, spec, {"chosen": list(chosen)})
            if objective is not None and (best is None or self.better(spec.objective, objective, best[0])):
                best = (objective, list(chosen))
        if best is None:
            return Result(INFEASIBLE, None, None)
        return Result(OPTIMAL, best[0], {"chosen": best[1]})

    def check(self, data: dict, spec: Spec, solution: dict) -> int | None:
        n_elements, n_sets = data["n_elements"], data["n_sets"]
        chosen = solution.get("chosen") if isinstance(solution, dict) else None
        if not isinstance(chosen, list) or len(chosen) != n_sets:
            return None
        if not all(isinstance(v, int) and not isinstance(v, bool) and v in (0, 1) for v in chosen):
            return None
        picked = {s for s in range(n_sets) if chosen[s]}
        requirement = _requirement(data, spec)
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
        if "coverage_cap" in spec.constraints and any(
            coverage[e] > data["coverage_cap"][e] for e in range(n_elements)
        ):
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
