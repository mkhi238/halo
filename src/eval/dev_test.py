"""Split every benchmark into a dev half for decisions and a test half for reporting.

Run: python -m src.eval.dev_test report <results.jsonl>...
     python -m src.eval.dev_test prompts <prompts.jsonl> <dev_prompts.jsonl>
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

from src.data.formulate.score_candidate import PASSED

logger = logging.getLogger(__name__)

HALVES = ("dev", "test")


def half_of(problem_id: str) -> str:
    """The half a benchmark problem belongs to, fixed by its id."""
    return HALVES[hashlib.sha256(f"benchmark:{problem_id}".encode()).digest()[0] % 2]


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tally(rows: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    """(passed, total) for every benchmark and half, and for each half over all benchmarks."""
    passed, total = Counter(), Counter()
    for row in rows:
        half = half_of(row["problem_id"])
        for key in ((row["source"], half), ("total", half)):
            total[key] += 1
            passed[key] += row["outcome"] == PASSED
    return {key: (passed[key], total[key]) for key in total}


def report(paths: list[Path]) -> str:
    tallies = {path.parent.name: tally(_read(path)) for path in paths}
    benchmarks = sorted({benchmark for counts in tallies.values() for benchmark, _ in counts} - {"total"})
    lines = [
        "| benchmark | " + " | ".join(f"{name} {half}" for name in tallies for half in HALVES) + " |",
        "|---" * (1 + 2 * len(tallies)) + "|",
    ]
    for benchmark in [*benchmarks, "total"]:
        cells = [counts.get((benchmark, half), (0, 0)) for counts in tallies.values() for half in HALVES]
        lines.append(f"| {benchmark} | " + " | ".join(f"{passed}/{total}" for passed, total in cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scores = sub.add_parser("report", help="dev and test pass counts, one column pair per results file")
    scores.add_argument("results", type=Path, nargs="+")
    prompts = sub.add_parser("prompts", help="keep only the dev prompts, for choosing between checkpoints")
    prompts.add_argument("prompts", type=Path)
    prompts.add_argument("out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "report":
        logger.info("%s", report(args.results))
        return
    rows = [row for row in _read(args.prompts) if half_of(row["problem_id"]) == "dev"]
    with args.out.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    logger.info("wrote %d dev prompts to %s", len(rows), args.out)


if __name__ == "__main__":
    main()
