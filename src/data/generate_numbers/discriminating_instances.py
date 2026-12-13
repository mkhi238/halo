"""Extra instances for grading a formulation: drawn so that each wrong version of a rule the reference MILP can be
mutated into gives a different result on at least one of them, which one instance's optimum alone does not."""

import argparse
import logging
import time
import zlib

import duckdb
import numpy as np

from src.data.formulate.score_candidate import SOLUTION_CHECK_FAILED
from src.data.generate_numbers.generate_numbers import sample_instance
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Spec, same_objective
from src.data.paradigms.ground_truth import ReferenceDisagreement
from src.data.paradigms.milp import SOLVERS
from src.data.paradigms.milp_rows import KINDS, Mutation, mutated, recording_rules
from src.data.problem_frameworks.problem_store import (
    ensure_problem_frameworks,
    get_instances,
    stored_spec,
    write_rule_instances,
)
from src.data.process_jobs import map_surviving_crashes
from src.data.store import connect, database_path, open_read_only

logger = logging.getLogger(__name__)

POOL = 20
MOST = 10
WRITE_EVERY = 50


def caught_versions(family: str, spec: Spec, instance: Instance, rng: np.random.Generator) -> frozenset[tuple]:
    """The (rule, kind) wrong versions of the reference model whose result on this instance differs from the true one;
    a wrong version whose solve does not finish counts as not caught, and an instance whose reference solve does not
    finish catches none."""
    try:
        with recording_rules() as rules:
            SOLVERS[family](instance.data, spec)
    except TimeoutError as exc:
        logger.warning("%s %s: instance not judged: %s", family, spec, exc)
        return frozenset()
    caught = set()
    for rule, count in rules.items():
        for kind in KINDS:
            if kind == "drop_one" and count == 1:
                continue
            with mutated(Mutation(rule, kind, int(rng.integers(count)))):
                try:
                    wrong = SOLVERS[family](instance.data, spec)
                except TimeoutError:
                    continue
            if wrong.status != instance.result.status or not same_objective(
                wrong.objective, instance.result.objective
            ):
                caught.add((rule, kind))
    return frozenset(caught)


def pick_instances(
    rng: np.random.Generator, family: str, spec: Spec, known: tuple[Instance, ...], pool: int = POOL, most: int = MOST
) -> tuple[tuple[Instance, ...], int, int]:
    """Up to `most` of `pool` fresh instances, chosen greedily to catch the wrong versions `known` misses; also how
    many wrong versions all of them catch and how many of those the known instances already catch."""
    covered = frozenset().union(*(caught_versions(family, spec, i, rng) for i in known))
    already = len(covered)
    draws = []
    for _ in range(pool):
        try:
            instance = sample_instance(rng, FAMILIES[family], spec, tiny=False)
        except (TimeoutError, ReferenceDisagreement) as exc:
            logger.warning("%s %s: draw skipped: %s", family, spec, exc)
            continue
        draws.append((instance, caught_versions(family, spec, instance, rng)))
    picked = []
    while draws and len(picked) < most:
        best = max(draws, key=lambda draw: len(draw[1] - covered))
        if not best[1] - covered:
            break
        picked.append(best[0])
        covered |= best[1]
        draws.remove(best)
    return tuple(picked), len(covered), already


def _pick_for(problem_id: str, family: str, objective: str, constraints: str, known: tuple[Instance, ...]) -> tuple:
    rng = np.random.default_rng(zlib.crc32(problem_id.encode()))
    return problem_id, *pick_instances(rng, family, stored_spec(objective, constraints), known)


def _pending(con: duckdb.DuckDBPyConnection, limit: int) -> list[tuple]:
    """Generated train problems with an answer that passed or failed only the solution check, and no rule instances
    drawn yet, mixing the families."""
    return con.execute(
        """
        SELECT p.problem_id, p.family, p.objective, p.constraints::VARCHAR
        FROM problem_frameworks.problems p
        ANTI JOIN problem_frameworks.rule_coverage c USING (problem_id)
        WHERE p.source = 'generated' AND p.split = 'train' AND EXISTS (
            SELECT 1 FROM problem_samples.candidates x WHERE x.problem_id = p.problem_id
            AND (x.outcome = 'passed' OR x.failure_reason LIKE '%' || ? || '%')
        )
        ORDER BY hash(p.problem_id) LIMIT ?
        """,
        [SOLUTION_CHECK_FAILED, limit],
    ).fetchall()


def _write(results: list[tuple]) -> None:
    with connect() as con:
        ensure_problem_frameworks(con)
        for problem_id, picked, caught, caught_by_stored in results:
            write_rule_instances(con, problem_id, picked, caught, caught_by_stored)


def draw_pending(limit: int, workers: int) -> int:
    """Draw rule instances for every pending problem, writing them in batches; returns how many problems were drawn."""
    with connect() as con:
        ensure_problem_frameworks(con)
    with open_read_only(database_path()) as con:
        pending = _pending(con, limit)
        jobs = [(*row, get_instances(con, row[0])) for row in pending]
    logger.info("%d problems to draw rule instances for", len(jobs))
    if not jobs:
        return 0
    done: list[tuple] = []
    for count, result in enumerate(map_surviving_crashes(_pick_for, jobs, workers), 1):
        done.append(result)
        logger.info(
            "%s: +%d instances, wrong versions caught %d -> %d", result[0], len(result[1]), result[3], result[2]
        )
        if len(done) >= WRITE_EVERY or count == len(jobs):
            try:
                _write(done)
                done = []
            except duckdb.IOException as exc:
                logger.warning("database busy, keeping %d results for the next write: %s", len(done), exc)
    while done:
        try:
            _write(done)
            done = []
        except duckdb.IOException as exc:
            logger.warning("database busy, retrying the last %d results in a minute: %s", len(done), exc)
            time.sleep(60)
    return len(jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    draw_pending(args.limit, args.workers)


if __name__ == "__main__":
    main()
