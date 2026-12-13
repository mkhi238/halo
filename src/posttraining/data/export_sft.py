"""Export solver-verified chats by problem split and audit held-out overlap."""

import argparse
import hashlib
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import duckdb

from src.data.formulate.formulate import SYSTEM_PROMPT, build_request
from src.data.formulate.response_format import (
    QUESTION_ARGUMENT,
    format_answer,
    milp_code_flaw,
    numbers_in_text_request,
    stated_numbers,
    with_data_literal,
)
from src.data.formulate.score_candidate import PASSED, score_candidate
from src.data.generate_numbers.generate_numbers import INSTANCES_PER_PROBLEM
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Spec
from src.data.paradigms import PARADIGMS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL
from src.data.problem_frameworks.problem_store import SPLITS, assign_splits, get_instances, split_for, stored_spec
from src.data.problem_samples.sample_ids import sample_id
from src.data.store import database_path, open_read_only, write_export
from src.eval.benchmark_overlap import MIN_JACCARD, NGRAM_SIZE, DescriptionIndex, benchmark_index

logger = logging.getLogger(__name__)

VAL_PERCENT = 10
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


def is_validation(problem_id: str) -> bool:
    """Whether a train problem is held out for SFT validation, by a hash independent of split_for."""
    digest = hashlib.sha256(f"validation:{problem_id}".encode()).digest()
    return int.from_bytes(digest, "big") % 100 < VAL_PERCENT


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


def balance_paradigms(rows: list[dict]) -> list[dict]:
    """Keep at most as many rows of each paradigm as the smallest paradigm has, chosen by a stable hash."""
    by_paradigm = defaultdict(list)
    for row in rows:
        by_paradigm[row["paradigm"]].append(row)
    keep = min(map(len, by_paradigm.values()), default=0)
    kept = {
        row["sample_id"]
        for group in by_paradigm.values()
        for row in sorted(group, key=lambda row: hashlib.sha256(row["sample_id"].encode()).digest())[:keep]
    }
    return [row for row in rows if row["sample_id"] in kept]


def data_in_code_row(
    con: duckdb.DuckDBPyConnection, problem_id: str, paradigm: str, code: str, family: str, description: str
) -> tuple[dict, str, tuple[Instance, ...]] | str:
    """The row stating the first optimal instance's numbers, answered by the verified code with that data written in,
    its answer code and the instance that code must solve; or why the code cannot be rewritten."""
    instance = next(i for i in get_instances(con, problem_id) if i.result.status == OPTIMAL)
    question = stated_numbers(description, instance.data)
    try:
        answer = with_data_literal(code, instance.data)
    except ValueError as error:
        return str(error)
    flaw = milp_code_flaw(answer) if paradigm == "milp" else None
    if flaw is not None:
        return flaw
    row = {
        "sample_id": sample_id(paradigm, problem_id, "data"),
        "problem_id": problem_id,
        "variant": 0,
        "paradigm": paradigm,
        "family": family,
        "source": "generated",
        "numbers_in_text": True,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": numbers_in_text_request(paradigm, question)},
            {"role": "assistant", "content": format_answer(paradigm, answer)},
        ],
    }
    return row, answer, (Instance({QUESTION_ARGUMENT: question}, instance.result),)


def answer_failure(family: str, spec: Spec, asked: tuple[Instance, ...], answer: str) -> str | None:
    """None when the answer reproduces each asked instance's status and objective, else its verdict and reason."""
    verdict = score_candidate(family, spec, asked, answer, check_solution=False)
    return None if verdict.outcome == PASSED else f"{verdict.outcome}: {verdict.reason}"


def data_in_code_rows(
    con: duckdb.DuckDBPyConnection, splits: dict[str, str], excluded: set[str], workers: int
) -> tuple[dict[str, list[dict]], Counter]:
    """Train and val rows from every rule-verified formulation, each kept only if its rewritten answer reproduces
    the instance's status and objective; also why the others were dropped."""
    verified = con.execute(
        """
        SELECT v.problem_id, v.paradigm, v.code, p.family, p.objective, p.constraints, d.text
        FROM problem_samples.verified_formulations v
        JOIN problem_frameworks.problems p USING (problem_id)
        JOIN problem_samples.descriptions d USING (problem_id)
        QUALIFY row_number() OVER (PARTITION BY v.problem_id, v.paradigm ORDER BY d.variant) = 1
        ORDER BY v.problem_id, v.paradigm
        """
    ).fetchall()
    dropped = Counter()
    graded = []
    for problem_id, paradigm, code, family, objective, constraints, description in verified:
        if problem_id in excluded or splits.get(problem_id) not in ANSWER_FILES:
            continue
        built = data_in_code_row(con, problem_id, paradigm, code, family, description)
        if isinstance(built, str):
            dropped[built] += 1
        else:
            graded.append((*built, stored_spec(objective, constraints)))

    def grade(item: tuple[dict, str, tuple[Instance, ...], Spec]) -> str | None:
        row, answer, asked, spec = item
        return answer_failure(row["family"], spec, asked, answer)

    rows: dict[str, list[dict]] = {name: [] for name in ANSWER_FILES.values()}
    with ThreadPoolExecutor(workers) as pool:
        for (row, *_), failure in zip(graded, pool.map(grade, graded), strict=True):
            if failure is None:
                rows[ANSWER_FILES[splits[row["problem_id"]]]].append(row)
            else:
                dropped[failure[:80]] += 1
    return rows, dropped


def overlap_audit(
    benchmarks: DescriptionIndex, descriptions: dict[str, list[str]], splits: dict[str, str]
) -> tuple[Counter, set[str], set[str]]:
    """Benchmark matches by table, the problems they block, and train problems near-duplicating a held-out one."""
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
    return benchmark_overlap, blocked, cross_split


def build_export(
    con: duckdb.DuckDBPyConnection, balance: bool = False, verified_only: bool = False, workers: int = 1
) -> tuple[dict[str, list[dict]], dict]:
    """Build the training splits, generated evaluation cases, and leakage audit; balance caps the train paradigms.
    verified_only keeps in train and val only answers from a rule-verified formulation: those rewritten for a
    numbers-in-text story, and the verified code itself with the data written in, re-graded on `workers` threads."""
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
    numbered = con.execute(
        """
        SELECT d.problem_id, d.text, c.paradigm, c.code
        FROM problem_samples.numbered_descriptions d
        JOIN problem_samples.numbered_candidates c USING (problem_id)
        WHERE c.outcome = 'passed' AND (NOT ? OR c.based_on IS NOT NULL)
        QUALIFY row_number() OVER (PARTITION BY d.problem_id, c.paradigm ORDER BY c.attempt) = 1
        ORDER BY d.problem_id, c.paradigm
        """,
        [verified_only],
    ).fetchall()
    for problem_id, text, _, _ in numbered:
        descriptions[problem_id].append(text)
    # A numbers-in-text answer replaces the generic answers of its own problem and paradigm in train and val.
    replaced = {(problem_id, paradigm) for problem_id, _, paradigm, _ in numbered}

    splits = {
        problem_id: _resolve_split(problem_id, recorded.get(problem_id))
        for problem_id in recorded.keys() | descriptions.keys()
    }
    benchmark_overlap, blocked, cross_split = overlap_audit(benchmarks, descriptions, splits)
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
                "numbers_in_text": False,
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
                    "instances": [i for i in problem.instances if i["status"] == OPTIMAL],
                }
                rows[CASE_FILES[split]].append(case)
            if (
                code is not None
                and split in ANSWER_FILES
                and not verified_only
                and (problem_id, paradigm) not in replaced
            ):
                if not code.strip():
                    raise ValueError(f"{paradigm}/{problem_id}/{variant}: passed candidate has empty code")
                answer = {"role": "assistant", "content": format_answer(paradigm, code)}
                rows[ANSWER_FILES[split]].append({**row, "prompt": [*row["prompt"], answer]})

    for problem_id, text, paradigm, code in numbered:
        split = splits[problem_id]
        if problem_id in blocked or problem_id in cross_split or split not in ANSWER_FILES:
            continue
        rows[ANSWER_FILES[split]].append(
            {
                "sample_id": sample_id(paradigm, problem_id, "numbers"),
                "problem_id": problem_id,
                "variant": 0,
                "paradigm": paradigm,
                "family": problems[problem_id].family,
                "source": "generated",
                "numbers_in_text": True,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": numbers_in_text_request(paradigm, text)},
                    {"role": "assistant", "content": format_answer(paradigm, code)},
                ],
            }
        )

    dropped = Counter()
    if verified_only:
        converted, dropped = data_in_code_rows(con, splits, blocked | cross_split, workers)
        for split, split_rows in converted.items():
            rows[split] += split_rows

    if balance:
        rows["train"] = balance_paradigms(rows["train"])
    audit = {
        "balanced_train_paradigms": balance,
        "verified_only": verified_only,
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
        "generic_answers_replaced": dict(sorted(Counter(paradigm for _, paradigm in replaced).items())),
        "data_in_code_dropped": dict(dropped),
        "numbers_in_text_rows": {
            split: sum(row["numbers_in_text"] for row in rows[split]) for split in ANSWER_FILES.values()
        },
    }
    for split in ANSWER_FILES.values():
        audit[f"{split}_rows_by_family_and_paradigm"] = dict(
            sorted(Counter(f"{row['family']} {row['paradigm']}" for row in rows[split]).items())
        )
    for split, split_rows in rows.items():
        by_problem = defaultdict(set)
        for row in split_rows:
            by_problem[row["problem_id"]].add(row["paradigm"])
        by_paradigms = Counter("+".join(sorted(paradigms)) for paradigms in by_problem.values())
        audit["problems_by_split_and_paradigms"][split] = dict(by_paradigms)
    return rows, audit


def export_sft(
    db_path: Path, output_dir: Path, balance: bool = False, verified_only: bool = False, workers: int = 1
) -> dict:
    """Write all JSONL files and their audit to a fresh local directory."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with open_read_only(db_path) as con:
        rows, audit = build_export(con, balance, verified_only, workers)
    if not (rows["train"] and rows["val"]):
        raise ValueError("SFT export requires at least one verified, audited example in both splits")
    write_export({FILES[split][0]: split_rows for split, split_rows in rows.items()}, audit, output_dir)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--assign-splits", action="store_true", help="fill missing problem splits in the DB and exit")
    parser.add_argument(
        "--balance-paradigms", action="store_true", help="cap each paradigm's train rows at the smallest one's count"
    )
    parser.add_argument(
        "--verified-only", action="store_true", help="train and val take only answers from rule-verified formulations"
    )
    parser.add_argument("--workers", type=int, default=1, help="threads re-grading the data-in-code answers")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.assign_splits:
        with duckdb.connect(str(args.db)) as con:
            logger.info("assigned %d problems", assign_splits(con))
    elif args.out_dir is None:
        parser.error("--out-dir is required unless --assign-splits is given")
    else:
        export_sft(args.db, args.out_dir, args.balance_paradigms, args.verified_only, args.workers)


if __name__ == "__main__":
    main()
