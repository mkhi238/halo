"""Re-score every passed MILP candidate under default solver settings; optionally mark the ones that now fail."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from src.data.formulate.score_candidate import FAILED, score_candidate
from src.data.generate_problem_framework.problem_types import Spec
from src.data.problem_frameworks.problem_store import get_instances
from src.data.store import connect, data_root, database_path, open_read_only

logger = logging.getLogger(__name__)


def failing_candidate_ids(workers: int) -> list[str]:
    """Candidate ids of passed MILP candidates that fail a fresh scoring; a timeout stays unverified, not failed."""
    with open_read_only(database_path()) as con:
        rows = con.execute(
            """
            SELECT c.candidate_id, c.problem_id, c.code, p.family, p.objective, p.constraints
            FROM problem_samples.candidates c JOIN problem_frameworks.problems p USING (problem_id)
            WHERE c.paradigm = 'milp' AND c.outcome = 'passed' ORDER BY c.candidate_id
            """
        ).fetchall()
        instances = {pid: get_instances(con, pid) for pid in {row[1] for row in rows}}

    def fails(row: tuple) -> bool:
        candidate_id, pid, code, family, objective, constraints = row
        spec = Spec(objective, tuple(json.loads(constraints)))
        return score_candidate(family, spec, instances[pid], code).outcome == FAILED

    with ThreadPoolExecutor(max_workers=workers) as pool:
        failed = list(pool.map(fails, rows))
    return [row[0] for row, bad in zip(rows, failed, strict=True) if bad]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--apply", action="store_true", help="mark the failing candidates failed (needs the write lock)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ids = failing_candidate_ids(args.workers)
    logs = data_root() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "rescore_milp_failing.json").write_text(json.dumps(ids))
    logger.info("%d passed MILP candidates fail under default settings", len(ids))
    if args.apply and ids:
        with connect() as con:
            con.execute(
                "UPDATE problem_samples.candidates SET outcome = ?, failure_reason = ? WHERE candidate_id IN (SELECT unnest(?))",
                [FAILED, "failed a re-score under default solver settings", ids],
            )


if __name__ == "__main__":
    main()
