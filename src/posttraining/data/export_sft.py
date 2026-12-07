"""Export solver-verified chats by problem split and audit held-out overlap."""

import argparse
import hashlib
import json
import logging
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import duckdb

from src.data.formulate.formulate import SYSTEM_PROMPT, build_request
from src.data.formulate.response_format import format_answer
from src.data.generate_numbers.generate_numbers import INSTANCES_PER_PROBLEM
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.paradigms import PARADIGMS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL
from src.data.problem_samples.sample_ids import sample_id
from src.data.store import database_path, open_read_only
from src.eval.benchmark_overlap import MIN_JACCARD, NGRAM_SIZE, DescriptionIndex, benchmark_index

logger = logging.getLogger(__name__)

EVAL_PERCENT = 10
GRPO_PERCENT = 20
VAL_PERCENT = 10
SPLITS = {"train", "grpo", "eval"}
CASE_FILES = {"eval": "heldout", "grpo": "grpo"}
ANSWER_FILES = {"train": "train", "val": "val"}
FILES = {
    "train": ("train_sft.jsonl", "SFT training rows: prompt plus the verified assistant answer."),
    "val": (
        "eval_sft.jsonl",
        "SFT validation rows from a held-out slice of train problems; Halo reads them as the test split for eval loss.",
    ),
    "heldout": (
        "heldout.jsonl",
        "Our evaluation/test split: prompts plus instances for solver scoring, including problems the teacher failed.",
    ),
    "grpo": ("grpo.jsonl", "Prompts plus instances for GRPO training only; no answers, never in the SFT rows."),
}


@dataclass(frozen=True)
class GeneratedProblem:
    family: str
    objective: str
    constraints: list[str]
    instances: list[dict]


def split_for(problem_id: str) -> str:
    """Return the split a problem_id hashes into; all its rewordings and paradigms share it."""
    bucket = int.from_bytes(hashlib.sha256(problem_id.encode()).digest(), "big") % 100
    if bucket < EVAL_PERCENT:
        return "eval"
    return "grpo" if bucket < EVAL_PERCENT + GRPO_PERCENT else "train"


def is_validation(problem_id: str) -> bool:
    """Whether a train problem is held out for SFT validation, by a hash independent of split_for."""
    digest = hashlib.sha256(f"validation:{problem_id}".encode()).digest()
    return int.from_bytes(digest, "big") % 100 < VAL_PERCENT


def assign_splits(con: duckdb.DuckDBPyConnection) -> int:
    """Fill the split of every generated problem that has none and return how many were filled."""
    missing = con.execute(
        "SELECT problem_id FROM problem_frameworks.problems WHERE source = 'generated' AND split IS NULL"
    ).fetchall()
    con.executemany(
        "UPDATE problem_frameworks.problems SET split = ? WHERE problem_id = ?",
        [(split_for(problem_id), problem_id) for (problem_id,) in missing],
    )
    return len(missing)


def _resolve_split(problem_id: str, recorded: str | None) -> str:
    split = split_for(problem_id) if recorded is None else recorded
    if split not in SPLITS:
        raise ValueError(f"{problem_id}: invalid split {recorded!r}")
    return "val" if split == "train" and is_validation(problem_id) else split


def _load_generated_problems(con: duckdb.DuckDBPyConnection) -> dict[str, GeneratedProblem]:
    generated = con.execute(
        """
        SELECT p.problem_id, p.family, p.objective, p.constraints,
               list((i.instance_id, i.data, i.status, i.true_optimum) ORDER BY i.instance_id)
                   FILTER (WHERE i.instance_id IS NOT NULL)
        FROM problem_frameworks.problems p
        LEFT JOIN problem_frameworks.instances i USING (problem_id)
        WHERE p.source = 'generated'
        GROUP BY ALL
        ORDER BY p.problem_id
        """
    ).fetchall()
    problems = {}
    for problem_id, family, objective, constraints, instances in generated:
        if instances is None or len(instances) != INSTANCES_PER_PROBLEM:
            raise ValueError(f"{problem_id}: incomplete generated ground truth")
        if not any(status == OPTIMAL for _, _, status, _ in instances) or any(
            status not in {OPTIMAL, INFEASIBLE} or (status == OPTIMAL) != (optimum is not None)
            for _, _, status, optimum in instances
        ):
            raise ValueError(f"{problem_id}: invalid generated ground truth")
        problems[problem_id] = GeneratedProblem(
            family,
            objective,
            json.loads(constraints),
            [
                {"instance_id": instance_id, "data": json.loads(data), "status": status, "true_optimum": optimum}
                for instance_id, data, status, optimum in instances
            ],
        )
    return problems


def build_export(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, list[dict]], dict]:
    """Build the training splits, generated evaluation cases, and leakage audit."""
    benchmarks, benchmark_counts = benchmark_index(con)
    problems = _load_generated_problems(con)
    recorded: dict[str, str] = {}
    descriptions: dict[str, list[str]] = defaultdict(list)
    external = Counter()
    for problem_id, split, source in con.execute(
        "SELECT problem_id, split, source FROM problem_frameworks.problems"
    ).fetchall():
        if source != "generated":
            external[source] += 1
        elif split is not None:
            recorded[problem_id] = split
    for problem_id, text in con.execute(
        "SELECT p.problem_id, d.text FROM problem_frameworks.problems p"
        " JOIN problem_samples.descriptions d USING (problem_id) WHERE p.source = 'generated'"
    ).fetchall():
        if not text.strip():
            raise ValueError(f"{problem_id}: empty generated description")
        descriptions[problem_id].append(text)

    splits = {
        problem_id: _resolve_split(problem_id, recorded.get(problem_id))
        for problem_id in recorded.keys() | descriptions.keys()
    }
    benchmark_overlap = Counter()
    blocked = set()
    unseen = DescriptionIndex()
    for problem_id, texts in descriptions.items():
        matches = set().union(*(benchmarks.find(text) for text in texts))
        if matches:
            benchmark_overlap.update(matches)
            blocked.add(problem_id)
        elif splits[problem_id] != "train":
            for text in texts:
                unseen.add(text, problem_id)

    cross_split = {
        problem_id
        for problem_id, texts in descriptions.items()
        if splits[problem_id] == "train" and problem_id not in blocked and any(unseen.find(text) for text in texts)
    }
    rows: dict[str, list[dict]] = {name: [] for name in FILES}
    for paradigm in PARADIGMS:
        candidates = con.execute(
            """
            SELECT p.problem_id, d.variant, d.text, c.code
            FROM problem_frameworks.problems p
            JOIN problem_samples.descriptions d USING (problem_id)
            LEFT JOIN problem_samples.candidates c
                ON c.problem_id = p.problem_id AND c.variant = d.variant AND c.paradigm = ? AND c.outcome = 'passed'
            WHERE p.source = 'generated' AND EXISTS (
                SELECT 1 FROM problem_samples.candidates x
                WHERE x.problem_id = p.problem_id AND x.variant = d.variant AND x.paradigm = ?
            )
            QUALIFY row_number() OVER (
                PARTITION BY p.problem_id, d.variant ORDER BY c.attempt, c.candidate_id
            ) = 1
            ORDER BY p.problem_id, d.variant
            """,
            [paradigm, paradigm],
        ).fetchall()
        for problem_id, variant, description, code in candidates:
            if problem_id in blocked or problem_id in cross_split:
                continue
            problem = problems[problem_id]
            row = {
                "sample_id": sample_id(paradigm, problem_id, variant),
                "problem_id": problem_id,
                "variant": variant,
                "paradigm": paradigm,
                "family": problem.family,
                "source": "generated",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_request(paradigm, description, FAMILIES[problem.family].solution_text),
                    },
                ],
            }
            split = splits[problem_id]
            if split in CASE_FILES:
                case = {
                    **row,
                    "objective": problem.objective,
                    "constraints": problem.constraints,
                    "instances": problem.instances,
                }
                rows[CASE_FILES[split]].append(case)
            if code is not None and split in ANSWER_FILES:
                if not code.strip():
                    raise ValueError(f"{paradigm}/{problem_id}/{variant}: passed candidate has empty code")
                answer = {"role": "assistant", "content": format_answer(paradigm, code)}
                rows[ANSWER_FILES[split]].append({**row, "prompt": [*row["prompt"], answer]})

    audit = {
        "files": {split: {"name": name, "contents": note} for split, (name, note) in FILES.items()},
        "benchmark_rows": benchmark_counts,
        "audited_generated_problems": len(descriptions),
        "excluded_benchmark_overlap_by_table": dict(benchmark_overlap),
        "excluded_benchmark_overlap_problems": len(blocked),
        "excluded_cross_split_overlap_problems": len(cross_split),
        "excluded_external_problem_rows": dict(external),
        "near_duplicate": {"word_ngram_size": NGRAM_SIZE, "minimum_jaccard": MIN_JACCARD},
        "rows_by_split_and_paradigm": {
            split: dict(Counter(row["paradigm"] for row in split_rows)) for split, split_rows in rows.items()
        },
        "problems_by_split_and_paradigms": {},
    }
    for split, split_rows in rows.items():
        by_problem = defaultdict(set)
        for row in split_rows:
            by_problem[row["problem_id"]].add(row["paradigm"])
        by_paradigms = Counter("+".join(sorted(paradigms)) for paradigms in by_problem.values())
        audit["problems_by_split_and_paradigms"][split] = dict(by_paradigms)
    return rows, audit


def export_sft(db_path: Path, output_dir: Path) -> dict:
    """Write all JSONL files and their audit to a fresh local directory."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with open_read_only(db_path) as con:
        rows, audit = build_export(con)
    if not (rows["train"] and rows["val"]):
        raise ValueError("SFT export requires at least one verified, audited example in both splits")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "export"
        staged.mkdir()
        for split, split_rows in rows.items():
            with (staged / FILES[split][0]).open("w", encoding="utf-8") as file:
                for row in split_rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        (staged / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged.rename(output_dir)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--assign-splits", action="store_true", help="fill missing problem splits in the DB and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.assign_splits:
        with duckdb.connect(str(args.db)) as con:
            logger.info("assigned %d problems", assign_splits(con))
    elif args.out_dir is None:
        parser.error("--out-dir is required unless --assign-splits is given")
    else:
        export_sft(args.db, args.out_dir)


if __name__ == "__main__":
    main()
