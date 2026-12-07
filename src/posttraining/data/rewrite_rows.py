"""Rewrite an SFT export: no rounding of MILP objectives, and half the problems with numbers in the question.

Run: python -m src.posttraining.data.rewrite_rows <export dir> <output dir> [--limit 50]
"""

import argparse
import ast
import hashlib
import json
import logging
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

import duckdb

from src.data.formulate.response_format import extract_code, format_answer
from src.data.formulate.score_candidate import PASSED, score_candidate
from src.data.generate_problem_framework.problem_types import Instance, Spec
from src.data.problem_frameworks.problem_store import get_instances
from src.data.store import database_path, open_read_only
from src.posttraining.data.inline_numbers import inline_row

logger = logging.getLogger(__name__)

SPLIT_FILES = ("train_sft.jsonl", "eval_sft.jsonl")


def _digest(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def _is_call(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name and bool(node.args)


def _rounded_value(node: ast.AST) -> ast.expr | None:
    if _is_call(node, "int") and _is_call(node.args[0], "round"):
        return node.args[0].args[0]
    return node.args[0] if _is_call(node, "round") else None


def unround(code: str) -> str:
    """Report the objective as the solver gives it: round(x) on it becomes float(x); the rest of the text is kept."""
    tree = ast.parse(code)
    in_objective = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "objective"
        for child in ast.walk(value)
    }
    lines = code.encode().splitlines(keepends=True)
    starts = [sum(map(len, lines[:index])) for index in range(len(lines))]
    spans: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        value = _rounded_value(node)
        if value is None:
            continue
        solver_value = any(isinstance(part, ast.Attribute) and part.attr == "fun" for part in ast.walk(value))
        if not solver_value and id(node) not in in_objective:
            continue
        start = starts[node.lineno - 1] + node.col_offset
        end = starts[node.end_lineno - 1] + node.end_col_offset
        if any(begin <= start and end <= stop for begin, stop, _ in spans):
            continue
        text = ast.get_source_segment(code, value)
        spans.append((start, end, text if _is_call(value, "float") else f"float({text})"))
    source = code.encode()
    for start, end, text in sorted(spans, reverse=True):
        source = source[:start] + text.encode() + source[end:]
    return source.decode()


def is_inlined(problem_id: str) -> bool:
    """Whether a problem's rows carry their numbers in the question; about half of all problems do."""
    return _digest(f"inline:{problem_id}") % 2 == 0


def rewrite_row(row: dict, spec: Spec, instances: tuple[Instance, ...]) -> tuple[dict, str]:
    """The first rewrite of a row that the grader passes, and its kind; the untouched row if none does."""
    answer = row["prompt"][-1]["content"]
    code = extract_code(answer, row["paradigm"])
    new_code = unround(code) if row["paradigm"] == "milp" else code
    unrounded = row
    if new_code != code:
        rewritten = {"role": "assistant", "content": format_answer(row["paradigm"], new_code)}
        unrounded = {**row, "prompt": [*row["prompt"][:-1], rewritten]}
    if is_inlined(row["problem_id"]):
        instance = instances[_digest(row["sample_id"]) % len(instances)]
        inlined = inline_row(unrounded, instance)
        inlined_code = extract_code(inlined["prompt"][-1]["content"], row["paradigm"])
        if score_candidate(row["family"], spec, (instance,), inlined_code).outcome == PASSED:
            return inlined, "inline"
    if unrounded is not row and score_candidate(row["family"], spec, instances, new_code).outcome == PASSED:
        return unrounded, "unrounded"
    return row, "unchanged"


def spread_sample(rows: list[dict], limit: int) -> list[dict]:
    """A deterministic sample that takes one row per family and paradigm in turn, one wording per problem."""
    groups: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in sorted(rows, key=lambda row: _digest(row["sample_id"])):
        groups[row["family"], row["paradigm"]].setdefault(row["problem_id"], row)
    turns = zip_longest(*(list(groups[key].values()) for key in sorted(groups)))
    return [row for turn in turns for row in turn if row is not None][:limit]


def rewrite_rows(con: duckdb.DuckDBPyConnection, rows: list[dict], workers: int) -> tuple[list[dict], Counter]:
    specs = {
        problem_id: Spec(objective, tuple(json.loads(constraints)))
        for problem_id, objective, constraints in con.execute(
            "SELECT problem_id, objective, constraints FROM problem_frameworks.problems"
        ).fetchall()
    }
    jobs = [(row, specs[row["problem_id"]], get_instances(con, row["problem_id"])) for row in rows]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: rewrite_row(*job), jobs))
    return [row for row, _ in results], Counter(kind for _, kind in results)


def rewrite_export(db_path: Path, export_dir: Path, output_dir: Path, workers: int, limit: int | None = None) -> dict:
    """Write a copy of the export with rewritten SFT rows and its audit; the other files are copied as they are."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    audit = json.loads((export_dir / "audit.json").read_text(encoding="utf-8"))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp, open_read_only(db_path) as con:
        staged = Path(temp) / "export"
        shutil.copytree(export_dir, staged, ignore=shutil.ignore_patterns("halo-dataset"))
        audit["rewrites"] = {}
        for name in SPLIT_FILES:
            rows = [json.loads(line) for line in (export_dir / name).read_text(encoding="utf-8").splitlines()]
            if limit:
                rows = spread_sample(rows, limit)
            rows, kinds = rewrite_rows(con, rows, workers)
            audit["rewrites"][name] = dict(kinds)
            with (staged / name).open("w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            logger.info("%s: %s", name, dict(kinds))
        (staged / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged.rename(output_dir)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--limit", type=int, help="pilot size per split, spread over families and paradigms")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rewrite_export(args.db, args.export_dir, args.output_dir, args.workers, args.limit)


if __name__ == "__main__":
    main()
