"""Rewrite verified SFT rows so the numbers sit in the question, and re-verify each rewritten answer.

Run: python -m src.posttraining.data.inline_numbers --rows <train_sft.jsonl> --out <inline.jsonl> [--limit 50]
"""

import argparse
import ast
import hashlib
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

import duckdb

from src.data.formulate.response_format import (
    INLINE_NUMBERS_TEXT,
    LIBRARY_RULES,
    extract_code,
    format_answer,
)
from src.data.formulate.score_candidate import PASSED, score_candidate
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Spec
from src.data.problem_frameworks.problem_store import get_instances
from src.data.store import database_path, open_read_only

logger = logging.getLogger(__name__)


def _digest(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def _value_lines(name: str, value: object, indent: str) -> list[str]:
    if isinstance(value, dict):
        lines = [f"{indent}- `{name}`:"]
        for key, item in value.items():
            lines += _value_lines(key, item, indent + "  ")
        return lines
    if isinstance(value, list) and value and all(isinstance(item, list) for item in value):
        rows = [f"{indent}  - row {index}: {json.dumps(item)}" for index, item in enumerate(value)]
        return [f"{indent}- `{name}`:", *rows]
    return [f"{indent}- `{name}`: {json.dumps(value)}"]


def render_values(data: dict) -> str:
    """Every value of one instance as a statement section, keyed by the names the story uses."""
    return "\n".join(["### Values", *(line for key, value in data.items() for line in _value_lines(key, value, ""))])


def inline_code(code: str, data: dict) -> str:
    """Make `solve` assign the instance's numbers to its argument before anything else, keeping the code's layout."""
    solve = next(
        (node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == "solve"), None
    )
    if solve is None or not solve.args.args:
        raise ValueError("code has no solve(data) function")
    first = solve.body[0]
    if first.lineno == solve.lineno:
        raise ValueError("solve body shares the def line")
    pad = " " * first.col_offset
    literal = [
        f"{pad}{solve.args.args[0].arg} = {{",
        *(f"{pad}    {k!r}: {v!r}," for k, v in data.items()),
        f"{pad}}}",
    ]
    lines = code.splitlines()
    return "\n".join([*lines[: first.lineno - 1], *literal, *lines[first.lineno - 1 :]])


def inline_row(row: dict, instance: Instance) -> dict:
    """The same verified example with one instance's numbers in the question and in the code."""
    system, user, answer = row["prompt"]
    description, found, _ = user["content"].partition("\n\nRequested paradigm:")
    code = extract_code(answer["content"], row["paradigm"])
    if not found or code is None:
        raise ValueError(f"{row['sample_id']}: not a generated formulation row")
    request = (
        f"{description}\n\n{render_values(instance.data)}\n\n"
        f"Requested paradigm: {row['paradigm'].upper()}. {LIBRARY_RULES[row['paradigm']]}\n"
        f"{INLINE_NUMBERS_TEXT}; {FAMILIES[row['family']].solution_text}."
    )
    return {
        **row,
        "sample_id": f"inline/{row['sample_id']}",
        "prompt": [
            system,
            {"role": "user", "content": request},
            {"role": "assistant", "content": format_answer(row["paradigm"], inline_code(code, instance.data))},
        ],
    }


def spread_sample(rows: list[dict], limit: int) -> list[dict]:
    """A deterministic sample that takes one row per family and paradigm in turn, one wording per problem."""
    groups: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in sorted(rows, key=lambda row: _digest(row["sample_id"])):
        groups[row["family"], row["paradigm"]].setdefault(row["problem_id"], row)
    turns = zip_longest(*(list(groups[key].values()) for key in sorted(groups)))
    return [row for turn in turns for row in turn if row is not None][:limit]


def build_rows(con: duckdb.DuckDBPyConnection, rows: list[dict], workers: int = 4) -> tuple[list[dict], Counter]:
    """Inline each row's numbers and keep the rows whose rewritten answer still passes the grader."""
    specs = {
        problem_id: Spec(objective, tuple(json.loads(constraints)))
        for problem_id, objective, constraints in con.execute(
            "SELECT problem_id, objective, constraints FROM problem_frameworks.problems"
        ).fetchall()
    }
    jobs = []
    for row in rows:
        instances = get_instances(con, row["problem_id"])
        jobs.append((row, instances[_digest(row["sample_id"]) % len(instances)]))

    def rewrite(job: tuple[dict, Instance]) -> tuple[dict, str]:
        row, instance = job
        inlined = inline_row(row, instance)
        code = extract_code(inlined["prompt"][-1]["content"], row["paradigm"])
        verdict = score_candidate(row["family"], specs[row["problem_id"]], (instance,), code)
        return inlined, verdict.outcome

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(rewrite, jobs))
    return [row for row, outcome in results if outcome == PASSED], Counter(outcome for _, outcome in results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="train_sft.jsonl from export_sft")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--limit", type=int, help="pilot size, spread over families and paradigms")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines()]
    if args.limit:
        rows = spread_sample(rows, args.limit)
    with open_read_only(args.db) as con:
        kept, outcomes = build_rows(con, rows, args.workers)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in kept)
    logger.info("re-verified %d rows: %s; wrote %d to %s", len(rows), dict(outcomes), len(kept), args.out)


if __name__ == "__main__":
    main()
