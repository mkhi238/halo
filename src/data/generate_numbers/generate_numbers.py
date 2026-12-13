"""Numbers for a problem framework: K instances with exact optima, every constraint binding."""

import argparse
import json
import logging

import numpy as np

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_problem_framework.family_catalog import FAMILIES, FamilyInfo
from src.data.generate_problem_framework.generate_problem_framework import sample_family, sample_spec
from src.data.generate_problem_framework.problem_types import Instance, Problem, Spec, same_objective
from src.data.paradigms.ground_truth import ReferenceDisagreement, solve_instance
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem
from src.data.store import connect

logger = logging.getLogger(__name__)

INSTANCES_PER_PROBLEM = 5
INFEASIBLE_RATE = 0.1
MAX_ATTEMPTS = 20
SPEC_ATTEMPTS = 20


def sample_instance(rng: np.random.Generator, family: FamilyInfo, spec: Spec, tiny: bool) -> Instance:
    numbers = NUMBER_MODULES[family.name]
    feasible = not (numbers.supports_infeasible(spec) and rng.random() < INFEASIBLE_RATE)
    data = numbers.sample(rng, spec, numbers.sample_size(rng, tiny), feasible)
    try:
        result = solve_instance(family.name, data, spec)
    except ReferenceDisagreement as exc:
        raise ReferenceDisagreement(f"{exc}; data: {json.dumps(data)}") from exc
    if result.status != (OPTIMAL if feasible else INFEASIBLE):
        raise RuntimeError(
            f"{family.name}: built a {'feasible' if feasible else 'infeasible'} instance, solved {result.status}"
        )
    return Instance(data, result)


def _changes_without(family: FamilyInfo, spec: Spec, dropped: str, instance: Instance) -> bool:
    kept = Spec(spec.objective, tuple(c for c in spec.constraints if c != dropped))
    relaxed = solve_instance(family.name, instance.data, kept)
    return relaxed.status != instance.result.status or not same_objective(relaxed.objective, instance.result.objective)


def is_binding(family: FamilyInfo, spec: Spec, instances: tuple[Instance, ...]) -> bool:
    """Whether dropping any one active constraint changes the result of at least one instance."""
    return all(any(_changes_without(family, spec, d, i) for i in instances) for d in spec.constraints)


def binding_rules(family: FamilyInfo, spec: Spec, instance: Instance) -> int:
    """How many active constraints change this instance's result when dropped, so its optimum alone checks them."""
    return sum(_changes_without(family, spec, d, instance) for d in spec.constraints)


def generate_problem(rng: np.random.Generator, family: FamilyInfo, tiny: bool = False) -> Problem:
    """One problem with INSTANCES_PER_PROBLEM solved instances; resamples instances, then the spec, until all bind."""
    for _ in range(SPEC_ATTEMPTS):
        spec = sample_spec(rng, family)
        for _ in range(MAX_ATTEMPTS):
            instances: tuple[Instance, ...] = ()
            try:
                instances = tuple(sample_instance(rng, family, spec, tiny) for _ in range(INSTANCES_PER_PROBLEM))
                if any(i.result.status == OPTIMAL for i in instances) and is_binding(family, spec, instances):
                    return Problem(family.name, spec, instances)
            except TimeoutError as exc:
                logger.warning("%s %s: reference solve timed out, redrawing: %s", family.name, spec, exc)
            except ReferenceDisagreement as exc:
                logger.warning(
                    "%s %s: references disagree, redrawing: %s; instances drawn: %s",
                    family.name,
                    spec,
                    exc,
                    json.dumps([i.data for i in instances]),
                )
        logger.info("%s: %s never binds; drawing a new spec", family.name, spec)
    raise RuntimeError(f"{family.name}: no binding spec after {SPEC_ATTEMPTS} draws")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=sorted(FAMILIES), help="one family; without it each problem draws a family"
    )
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(args.seed)
    with connect() as con:
        ensure_problem_frameworks(con)
        for index in range(args.count):
            family = FAMILIES[args.family] if args.family else sample_family(rng)
            problem = generate_problem(rng, family)
            problem_id = f"{family.name}-s{args.seed}-{index:05d}"
            write_problem(con, problem_id, problem)
            logger.info("%s %s %s", problem_id, problem.spec.objective, ",".join(problem.spec.constraints))


if __name__ == "__main__":
    main()
