"""Random problems of a family: active constraints, K instances with exact optima, every constraint binding."""

import argparse
import logging

import numpy as np

from src.data.families import FAMILIES
from src.data.families.base import INFEASIBLE, OPTIMAL, FamilyBase, Instance, Problem
from src.data.ground_truth import solve_instance
from src.data.problem_store import PARADIGMS, ensure_paradigm_schema, write_problem
from src.data.store import connect

logger = logging.getLogger(__name__)

INSTANCES_PER_PROBLEM = 5
INFEASIBLE_RATE = 0.1
MAX_ATTEMPTS = 50


def _sample_constraints(rng: np.random.Generator, family: FamilyBase) -> tuple[str, ...]:
    count = int(rng.integers(0, len(family.constraints) + 1))
    picked = rng.choice(len(family.constraints), size=count, replace=False)
    return tuple(family.constraints[i] for i in sorted(picked))


def _sample_instance(
    rng: np.random.Generator, family: FamilyBase, constraints: tuple[str, ...], tiny: bool
) -> Instance:
    feasible = not (family.supports_infeasible(constraints) and rng.random() < INFEASIBLE_RATE)
    data = family.sample(rng, constraints, family.sample_size(rng, tiny), feasible)
    result = solve_instance(family, data, constraints)
    if result.status != (OPTIMAL if feasible else INFEASIBLE):
        raise RuntimeError(
            f"{family.name}: built a {'feasible' if feasible else 'infeasible'} instance, solved {result.status}"
        )
    return Instance(data, result)


def is_binding(family: FamilyBase, constraints: tuple[str, ...], instances: tuple[Instance, ...]) -> bool:
    """Whether dropping any one active constraint changes the result of at least one instance."""
    for dropped in constraints:
        kept = tuple(c for c in constraints if c != dropped)
        relaxed = [solve_instance(family, i.data, kept) for i in instances]
        if all(
            (r.status, r.objective) == (i.result.status, i.result.objective)
            for r, i in zip(relaxed, instances, strict=True)
        ):
            return False
    return True


def generate_problem(rng: np.random.Generator, family: FamilyBase, tiny: bool = False) -> Problem:
    """One problem with INSTANCES_PER_PROBLEM solved instances, resampling until every constraint is binding."""
    constraints = _sample_constraints(rng, family)
    for _ in range(MAX_ATTEMPTS):
        instances = tuple(_sample_instance(rng, family, constraints, tiny) for _ in range(INSTANCES_PER_PROBLEM))
        if any(i.result.status == OPTIMAL for i in instances) and is_binding(family, constraints, instances):
            return Problem(family.name, constraints, instances)
    raise RuntimeError(f"{family.name}: no binding instance set for {constraints} after {MAX_ATTEMPTS} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--paradigm", choices=PARADIGMS, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(args.seed)
    family = FAMILIES[args.family]
    with connect() as con:
        ensure_paradigm_schema(con, args.paradigm)
        for index in range(args.count):
            problem = generate_problem(rng, family)
            problem_id = f"{family.name}-s{args.seed}-{index:05d}"
            write_problem(con, args.paradigm, problem_id, problem)
            logger.info("%s %s", problem_id, ",".join(problem.constraints) or "base")


if __name__ == "__main__":
    main()
