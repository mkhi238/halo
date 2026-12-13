"""Build the numeric public-benchmark set from the eval schema: the graded rows and their MILP prompts as SFT asks.

Run: python -m src.eval.benchmark_prompts --db <duckdb> --out-dir <dir>   (writes eval_data.jsonl and prompts.jsonl)
"""

import argparse
import json
import logging
from pathlib import Path

import duckdb

from src.data.formulate.response_format import SFT_SYSTEM_PROMPT, numbers_in_text_request
from src.eval.score_benchmarks import export_eval

logger = logging.getLogger(__name__)

NON_NUMERIC = frozenset({"dcp_bench_open"})


def numeric_problems(eval_rows: list[dict]) -> list[dict]:
    """The rows graded by objective value: every table but the constraint-programming one, gold answer present."""
    return [r for r in eval_rows if r["source"] not in NON_NUMERIC and r["answer"] is not None]


def prompt_row(problem: dict) -> dict:
    return {
        "problem_id": problem["problem_id"],
        "set": problem["source"],
        "paradigm": "milp",
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": numbers_in_text_request("milp", problem["description"].strip())},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="opened read-only")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    every = args.out_dir / "eval_all.jsonl"
    with duckdb.connect(str(args.db), read_only=True) as con:
        export_eval(con, every)
    problems = numeric_problems([json.loads(line) for line in every.read_text(encoding="utf-8").splitlines()])
    every.unlink()
    for name, rows in (("eval_data.jsonl", problems), ("prompts.jsonl", [prompt_row(p) for p in problems])):
        (args.out_dir / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    logger.info("%d problems written to %s", len(problems), args.out_dir)


if __name__ == "__main__":
    main()
