"""Generate, describe and formulate problems per family until every family holds its quota of verified rewordings."""

import argparse
import logging
import math

import numpy as np

from src.data.formulate.formulate import formulate_pending
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.paradigms import PARADIGMS
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.store import connect
from src.data.story.describe import describe_pending

logger = logging.getLogger(__name__)

VARIANTS = 2
MIN_PASS_RATE = 0.2
ROUND_PROBLEMS_CAP = 300
MAX_ROUNDS = 6
UNLIMITED = 10**6
DESCRIBE_WORKERS = 12
FORMULATE_WORKERS = 16


def problems_needed(shortfall: int, pass_rate: float) -> int:
    """Problems to generate so that their rewordings, at this pass rate, cover the shortfall."""
    return min(ROUND_PROBLEMS_CAP, math.ceil(shortfall / (VARIANTS * max(pass_rate, MIN_PASS_RATE))))


def family_standing(con, paradigm: str) -> dict[str, tuple[int, float]]:
    """Per family the paradigm takes: verified rewordings in the paradigm and the pass rate over formulated ones."""
    rows = con.execute(
        """
        SELECT p.family,
               count(DISTINCT CASE WHEN c.outcome = 'passed' THEN c.problem_id || '/' || c.variant END),
               count(DISTINCT c.problem_id || '/' || c.variant)
        FROM problem_frameworks.problems p
        LEFT JOIN problem_samples.candidates c ON c.problem_id = p.problem_id AND c.paradigm = ?
        WHERE p.source = 'generated'
        GROUP BY 1
        """,
        [paradigm],
    ).fetchall()
    standing = {family: (passed, passed / tried if tried else 1.0) for family, passed, tried in rows}
    return {family: standing.get(family, (0, 1.0)) for family, info in FAMILIES.items() if paradigm in info.paradigms}


def fill_paradigm(paradigm: str, quota: int, seed: int) -> None:
    for round_index in range(1, 1 + MAX_ROUNDS):
        with connect() as con:
            ensure_problem_frameworks(con)
            ensure_problem_samples(con)
            standing = family_standing(con, paradigm)
            short = {
                f: problems_needed(quota - passed, rate) for f, (passed, rate) in standing.items() if passed < quota
            }
            if not short:
                logger.info("%s: every family holds %d", paradigm, quota)
                return
            logger.info("%s round %d: problems to generate %s", paradigm, round_index, short)
            for family_index, (family_name, count) in enumerate(sorted(short.items())):
                round_seed = seed + 100_000 * PARADIGMS.index(paradigm) + 1000 * round_index + family_index
                rng = np.random.default_rng(round_seed)
                for index in range(count):
                    problem = generate_problem(rng, FAMILIES[family_name])
                    write_problem(con, f"{family_name}-s{round_seed}-{index:05d}", problem)
        describe_pending(VARIANTS, UNLIMITED, DESCRIBE_WORKERS, seed + round_index)
        logger.info(
            "%s round %d outcomes: %s",
            paradigm,
            round_index,
            formulate_pending(paradigm, UNLIMITED, FORMULATE_WORKERS),
        )
    logger.warning("%s: quota not reached after %d rounds", paradigm, MAX_ROUNDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paradigm", choices=PARADIGMS, required=True)
    parser.add_argument("--quota", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fill_paradigm(args.paradigm, args.quota, args.seed)


if __name__ == "__main__":
    main()
