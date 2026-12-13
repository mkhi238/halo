"""Fill the integer-programming set: per family, verified train problems split between MILP and CP until each paradigm
holds its quota. A problem counts once it passes the rule-instance check, never when it is merely generated."""

import argparse
import logging
import math
from dataclasses import dataclass

import duckdb
import numpy as np

from src.data.formulate.formulate import Teacher, formulate_pending, verify_pending
from src.data.generate_numbers.discriminating_instances import draw_pending
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Problem
from src.data.llm.llm import OPENROUTER_TEACHER
from src.data.problem_frameworks.problem_store import (
    EVAL_PERCENT,
    GRPO_PERCENT,
    assign_splits,
    ensure_problem_frameworks,
    write_problem,
)
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.process_jobs import map_surviving_crashes
from src.data.store import connect, database_path, open_read_only
from src.data.story.describe import describe_pending

logger = logging.getLogger(__name__)

INTEGER_FAMILIES = (
    "knapsack",
    "graph_coloring",
    "assignment",
    "bin_packing",
    "facility_location",
    "set_cover",
    "production_planning",
    "transportation",
    "job_shop",
    "tsp",
    "network_flow",
    "diet",
    "flow_shop",
    "aircraft_landing",
    "facility_dispersion",
)
QUOTA_PARADIGMS = ("milp", "cp")
QUOTA = 333
TEACHER = Teacher("openrouter", OPENROUTER_TEACHER)
DEFAULT_YIELD = 0.4
MIN_YIELD = 0.2
MIN_TRIED_FOR_YIELD = 20
ROUND_PROBLEMS_CAP = 400
MAX_ROUNDS = 8
TRAIN_SHARE = (100 - EVAL_PERCENT - GRPO_PERCENT) / 100
UNLIMITED = 10**6
GENERATE_WORKERS = 6
DESCRIBE_WORKERS = 12
FORMULATE_WORKERS = 16
CHECK_WORKERS = 6


@dataclass(frozen=True)
class Standing:
    verified: dict[str, int]
    tried: dict[str, int]
    verified_any: dict[str, int]

    def yield_of(self, paradigm: str) -> float:
        """Verified over answered problems in the paradigm, DEFAULT_YIELD until enough were answered."""
        if self.tried[paradigm] < MIN_TRIED_FOR_YIELD:
            return DEFAULT_YIELD
        return max(MIN_YIELD, self.verified_any[paradigm] / self.tried[paradigm])


def split_both(milp_only: int, cp_only: int, both: int, quota: int) -> dict[str, int]:
    """Problems verified in each paradigm once those verified in both go to MILP while it is short, then to CP."""
    to_milp = min(both, max(0, quota - milp_only))
    return {"milp": milp_only + to_milp, "cp": cp_only + both - to_milp}


def problems_to_answer(shortfall: int, expected_yield: float, cap: int = ROUND_PROBLEMS_CAP) -> int:
    """Fresh problems to answer so that, at this yield, the shortfall is covered; capped per round."""
    return min(cap, math.ceil(shortfall / max(expected_yield, MIN_YIELD)))


def answer_plan(standing: dict[str, Standing], families: list[str], cap: int) -> dict[tuple[str, str], int]:
    """Fresh problems to answer per short (family, paradigm) among `families`, at most `cap` each."""
    return {
        (family, paradigm): problems_to_answer(QUOTA - s.verified[paradigm], s.yield_of(paradigm), cap)
        for family, s in standing.items()
        if family in families
        for paradigm in QUOTA_PARADIGMS
        if s.verified[paradigm] < QUOTA
    }


def family_standing(con: duckdb.DuckDBPyConnection) -> dict[str, Standing]:
    """Per integer family, its train problems verified and answered in MILP and CP."""
    rows = con.execute(
        """
        WITH v AS (
            SELECT problem_id, bool_or(paradigm = 'milp') m, bool_or(paradigm = 'cp') c
            FROM problem_samples.verified_formulations GROUP BY 1
        ), t AS (
            SELECT problem_id, bool_or(paradigm = 'milp') m, bool_or(paradigm = 'cp') c
            FROM problem_samples.candidates GROUP BY 1
        )
        SELECT p.family,
               count(*) FILTER (WHERE v.m AND NOT v.c), count(*) FILTER (WHERE v.c AND NOT v.m),
               count(*) FILTER (WHERE v.m AND v.c), count(*) FILTER (WHERE v.m), count(*) FILTER (WHERE v.c),
               count(*) FILTER (WHERE t.m), count(*) FILTER (WHERE t.c)
        FROM problem_frameworks.problems p
        LEFT JOIN v USING (problem_id) LEFT JOIN t USING (problem_id)
        WHERE p.source = 'generated' AND p.split = 'train' AND list_contains(?, p.family)
        GROUP BY 1
        """,
        [list(INTEGER_FAMILIES)],
    ).fetchall()
    found = {
        family: Standing(
            split_both(milp_only, cp_only, both, QUOTA), {"milp": tried_m, "cp": tried_c}, {"milp": any_m, "cp": any_c}
        )
        for family, milp_only, cp_only, both, any_m, any_c, tried_m, tried_c in rows
    }
    empty = Standing(
        dict.fromkeys(QUOTA_PARADIGMS, 0), dict.fromkeys(QUOTA_PARADIGMS, 0), dict.fromkeys(QUOTA_PARADIGMS, 0)
    )
    return {family: found.get(family, empty) for family in INTEGER_FAMILIES}


def fresh_problems(con: duckdb.DuckDBPyConnection, family: str) -> list[str]:
    """Described train problems of the family that no teacher has answered in any paradigm, in a stable order."""
    return [
        problem_id
        for (problem_id,) in con.execute(
            """
            SELECT p.problem_id FROM problem_frameworks.problems p
            WHERE p.source = 'generated' AND p.split = 'train' AND p.family = ?
              AND EXISTS (SELECT 1 FROM problem_samples.descriptions d WHERE d.problem_id = p.problem_id)
              AND NOT EXISTS (SELECT 1 FROM problem_samples.candidates c WHERE c.problem_id = p.problem_id)
            ORDER BY hash(p.problem_id)
            """,
            [family],
        ).fetchall()
    ]


def _generate(family: str, seed: int, index: int) -> tuple[str, Problem]:
    rng = np.random.default_rng([seed, index])
    return f"{family}-s{seed}-{index:05d}", generate_problem(rng, FAMILIES[family])


def generate_problems(wanted: dict[str, int], seed: int) -> None:
    """Generate, store and split `wanted[family]` new problems per family, then describe every undescribed problem."""
    jobs = [
        (family, seed + offset, index)
        for offset, (family, count) in enumerate(wanted.items())
        for index in range(count)
    ]
    if not jobs:
        return
    logger.info("generating %s", wanted)
    with connect() as con:
        ensure_problem_frameworks(con)
        for problem_id, problem in map_surviving_crashes(_generate, jobs, GENERATE_WORKERS):
            write_problem(con, problem_id, problem)
        logger.info("assigned splits to %d problems", assign_splits(con))
    logger.info("described %d", describe_pending(1, UNLIMITED, DESCRIBE_WORKERS, seed, sorted(wanted)))


def unverified_answers(con: duckdb.DuckDBPyConnection, paradigm: str) -> list[str]:
    """Integer-family train problems with a passed answer in the paradigm, not yet failed by the rule check, and no
    verified formulation in it."""
    return [
        problem_id
        for (problem_id,) in con.execute(
            """
            SELECT DISTINCT p.problem_id FROM problem_frameworks.problems p
            JOIN problem_samples.candidates c USING (problem_id)
            ANTI JOIN (SELECT problem_id FROM problem_samples.verified_formulations WHERE paradigm = ?) v
                USING (problem_id)
            WHERE p.source = 'generated' AND p.split = 'train' AND list_contains(?, p.family)
              AND c.paradigm = ? AND c.outcome = 'passed'
              AND c.candidate_id NOT IN (SELECT candidate_id FROM problem_samples.failed_verifications)
            ORDER BY p.problem_id
            """,
            [paradigm, list(INTEGER_FAMILIES), paradigm],
        ).fetchall()
    ]


def check_answered() -> None:
    """Draw the pending rule instances, then verify every passed answer not yet verified."""
    draw_pending(UNLIMITED, CHECK_WORKERS)
    for paradigm in QUOTA_PARADIGMS:
        with open_read_only(database_path()) as con:
            ids = unverified_answers(con, paradigm)
        if ids:
            logger.info(
                "%s verified: %s", paradigm, verify_pending(paradigm, UNLIMITED, CHECK_WORKERS, None, problem_ids=ids)
            )


def fill_round(round_index: int, seed: int, families: list[str], cap: int, hints: bool) -> bool:
    """One round: answer up to `cap` fresh problems per short family of `families` and paradigm, then check them; True
    when none of them is short."""
    with open_read_only(database_path()) as con:
        standing = family_standing(con)
        for family, s in standing.items():
            logger.info("%-20s MILP %3d  CP %3d", family, s.verified["milp"], s.verified["cp"])
        plan = answer_plan(standing, families, cap)
        if not plan:
            return True
        fresh = {family: fresh_problems(con, family) for family, _ in plan}
    missing = {
        family: math.ceil((sum(k for (f, _), k in plan.items() if f == family) - len(fresh[family])) / TRAIN_SHARE)
        for family in fresh
    }
    generate_problems({family: count for family, count in missing.items() if count > 0}, seed + 100 * round_index)
    with open_read_only(database_path()) as con:
        fresh = {family: fresh_problems(con, family) for family in fresh}
    chosen = {paradigm: [] for paradigm in QUOTA_PARADIGMS}
    for (family, paradigm), count in sorted(plan.items()):
        chosen[paradigm] += fresh[family][:count]
        fresh[family] = fresh[family][count:]
    logger.info("round %d answering %s", round_index, {p: len(ids) for p, ids in chosen.items()})
    for paradigm, ids in chosen.items():
        if ids:
            logger.info(
                "%s: %s",
                paradigm,
                formulate_pending(paradigm, UNLIMITED, FORMULATE_WORKERS, None, TEACHER, ids, hints),
            )
    check_answered()
    return False


def fill(seed: int, families: list[str], cap: int, rounds: int, hints: bool) -> None:
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
    check_answered()
    for round_index in range(1, rounds + 1):
        if fill_round(round_index, seed, families, cap, hints):
            logger.info("%s each hold %d MILP and %d CP problems", families, QUOTA, QUOTA)
            return
    with open_read_only(database_path()) as con:
        short = {
            f: s.verified
            for f, s in family_standing(con).items()
            if f in families and min(s.verified.values()) < QUOTA
        }
    logger.warning("quota not reached after %d rounds: %s", rounds, short)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="unused by earlier problem ids")
    parser.add_argument("--family", action="append", choices=INTEGER_FAMILIES, help="repeatable; default all")
    parser.add_argument("--round-cap", type=int, default=ROUND_PROBLEMS_CAP, help="problems per family and paradigm")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--hints", action="store_true", help="add the family hint to the teacher's request")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fill(args.seed, args.family or list(INTEGER_FAMILIES), args.round_cap, args.rounds, args.hints)


if __name__ == "__main__":
    main()
