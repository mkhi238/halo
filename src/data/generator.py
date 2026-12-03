"""Random problems of a family: active constraints, K instances with exact optima, every constraint binding."""

import argparse
import logging

import numpy as np

from src.data.families import FAMILIES
from src.data.families.base import INFEASIBLE, OPTIMAL, FamilyBase, Instance, Problem, Spec
from src.data.ground_truth import solve_instance
from src.data.problem_store import PARADIGMS, ensure_paradigm_schema, write_problem
from src.data.store import connect

logger = logging.getLogger(__name__)

INSTANCES_PER_PROBLEM = 5
INFEASIBLE_RATE = 0.1
MAX_ATTEMPTS = 20
SPEC_ATTEMPTS = 20
CONSTRAINT_COUNT_WEIGHTS = {1: 0.1, 2: 0.3, 3: 0.3, 4: 0.2, 5: 0.1}


def sample_spec(rng: np.random.Generator, family: FamilyBase) -> Spec:
    """A random objective and 1-5 active constraints, weighted towards 2-4."""
    counts, weights = zip(*CONSTRAINT_COUNT_WEIGHTS.items(), strict=True)
    count = int(rng.choice(counts, p=weights))
    picked = rng.choice(len(family.constraints), size=min(count, len(family.constraints)), replace=False)
    objective = family.objectives[int(rng.integers(0, len(family.objectives)))]
    return Spec(objective, tuple(family.constraints[i] for i in sorted(picked)))


def _sample_instance(rng: np.random.Generator, family: FamilyBase, spec: Spec, tiny: bool) -> Instance:
    feasible = not (family.supports_infeasible(spec) and rng.random() < INFEASIBLE_RATE)
    data = family.sample(rng, spec, family.sample_size(rng, tiny), feasible)
    result = solve_instance(family, data, spec)
    if result.status != (OPTIMAL if feasible else INFEASIBLE):
        raise RuntimeError(
            f"{family.name}: built a {'feasible' if feasible else 'infeasible'} instance, solved {result.status}"
        )
    return Instance(data, result)


def is_binding(family: FamilyBase, spec: Spec, instances: tuple[Instance, ...]) -> bool:
    """Whether dropping any one active constraint changes the result of at least one instance."""
    for dropped in spec.constraints:
        kept = Spec(spec.objective, tuple(c for c in spec.constraints if c != dropped))
        relaxed = [solve_instance(family, i.data, kept) for i in instances]
        if all(
            (r.status, r.objective) == (i.result.status, i.result.objective)
            for r, i in zip(relaxed, instances, strict=True)
        ):
            return False
    return True


def generate_problem(rng: np.random.Generator, family: FamilyBase, tiny: bool = False) -> Problem:
    """One problem with INSTANCES_PER_PROBLEM solved instances; resamples instances, then the spec, until all bind."""
    for _ in range(SPEC_ATTEMPTS):
        spec = sample_spec(rng, family)
        for _ in range(MAX_ATTEMPTS):
            instances = tuple(_sample_instance(rng, family, spec, tiny) for _ in range(INSTANCES_PER_PROBLEM))
            if any(i.result.status == OPTIMAL for i in instances) and is_binding(family, spec, instances):
                return Problem(family.name, spec, instances)
        logger.info("%s: %s never binds; drawing a new spec", family.name, spec)
    raise RuntimeError(f"{family.name}: no binding spec after {SPEC_ATTEMPTS} draws")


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
            logger.info("%s %s %s", problem_id, problem.spec.objective, ",".join(problem.spec.constraints))


if __name__ == "__main__":
    main()
