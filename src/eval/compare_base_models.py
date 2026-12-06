"""Compare untrained models: build one prompt set from benchmarks and generated problems, then score each model's answers."""

import argparse
import json
import logging
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import duckdb

from src.data.formulate.formulate import (
    LIBRARY_RULES,
    SYSTEM_PROMPT,
    build_request,
    extract_code,
    fewshot_messages,
)
from src.data.formulate.score_candidate import (
    FAILED,
    PASSED,
    UNVERIFIED,
    WHOLE_RUN_TIMEOUT,
    run_candidate,
    score_candidate,
)
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.data.paradigms.solver_status import OPTIMAL
from src.data.pre_post_training.evaluate_data_generator import open_read_only
from src.data.problem_frameworks.problem_store import get_instances
from src.data.problem_samples.sample_ids import sample_id
from src.data.store import data_root
from src.eval.score_benchmarks import matches_answer

logger = logging.getLogger(__name__)

BENCHMARKS = ("industryor", "mamo_complexlp", "optmath_bench", "logior")
INLINE_DATA_TEXT = (
    "The function receives an empty dict as data: every number is in the statement above. Return the solution as None."
)


def prompt_key(row: dict) -> tuple[str, str, str]:
    return row["set"], row["paradigm"], row["id"]


def index_answers(prompts: list[dict], rows: list[dict]) -> dict[tuple[str, str, str], str]:
    """Index new answer files by prompt key and recover complete legacy files in their original order."""
    prompt_keys = {prompt_key(prompt) for prompt in prompts}
    sample_ids = {prompt["sample_id"] for prompt in prompts if "sample_id" in prompt}
    if len(prompt_keys) != len(prompts) or len(sample_ids) != sum("sample_id" in prompt for prompt in prompts):
        raise ValueError("Prompt file contains duplicate sample identities")
    if not rows:
        return {}
    if all("set" in row and "paradigm" in row for row in rows):
        indexed = {prompt_key(row): row["text"] for row in rows}
        if len(indexed) != len(rows):
            raise ValueError("Answer file contains duplicate prompt keys")
        if indexed.keys() - prompt_keys:
            raise ValueError("Answer file contains keys absent from the prompt file")
        expected_ids = {prompt_key(prompt): prompt.get("sample_id") for prompt in prompts}
        for row in rows:
            if "sample_id" in row and row["sample_id"] != expected_ids[prompt_key(row)]:
                raise ValueError(f"Answer sample ID disagrees with prompt: {row['sample_id']}")
        return indexed
    if any("set" in row or "paradigm" in row for row in rows):
        raise ValueError("Answer file mixes qualified and legacy prompt IDs")
    if [row["id"] for row in rows] == [prompt["id"] for prompt in prompts]:
        return {prompt_key(prompt): row["text"] for prompt, row in zip(prompts, rows, strict=True)}
    by_id = {}
    for prompt in prompts:
        key = prompt_key(prompt)
        by_id.setdefault(prompt["id"], []).append(key)
    indexed = {}
    for row in rows:
        keys = by_id.get(row["id"], [])
        if len(keys) != 1:
            raise ValueError(f"Legacy answer ID {row['id']!r} requires the original complete prompt order")
        (key,) = keys
        if key in indexed:
            raise ValueError(f"Duplicate legacy answer ID {row['id']!r}")
        indexed[key] = row["text"]
    return indexed


def _messages(paradigm: str, user: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *fewshot_messages(paradigm),
        {"role": "user", "content": user},
    ]


def benchmark_prompts(con: duckdb.DuckDBPyConnection, per_benchmark: int, seed: int) -> list[dict]:
    """MILP prompts for a random sample of each benchmark; the gold answer is the expected objective."""
    rows = []
    for table in BENCHMARKS:
        problems = con.execute(
            f"SELECT problem_id, description, answer FROM eval.{table} ORDER BY hash(problem_id || ?) LIMIT ?",
            [str(seed), per_benchmark],
        ).fetchall()
        for problem_id, description, answer in problems:
            user = f"{description}\n\nRequested paradigm: MILP. {LIBRARY_RULES['milp']}\n{INLINE_DATA_TEXT}"
            rows.append(
                {
                    "id": problem_id,
                    "sample_id": f"benchmark/{table}/{problem_id}",
                    "set": table,
                    "paradigm": "milp",
                    "answer": answer,
                    "messages": _messages("milp", user),
                }
            )
    return rows


def generated_prompts(con: duckdb.DuckDBPyConnection, paradigm: str, per_family: int, seed: int) -> list[dict]:
    """Prompts for generated problems, exactly as formulate sends them; scored against the stored instances."""
    rows = []
    problems = con.execute(
        """
        SELECT p.problem_id, p.family, p.objective, p.constraints, d.text FROM problem_frameworks.problems p
        JOIN problem_samples.descriptions d ON d.problem_id = p.problem_id AND d.variant = 0
        WHERE p.source = 'generated' AND list_contains(?, p.family)
        QUALIFY row_number() OVER (PARTITION BY p.family ORDER BY hash(p.problem_id || ?)) <= ?
        """,
        [[name for name, info in FAMILIES.items() if paradigm in info.paradigms], str(seed), per_family],
    ).fetchall()
    for problem_id, family, objective, constraints, text in problems:
        user = build_request(paradigm, text, FAMILIES[family].solution_text)
        rows.append(
            {
                "id": problem_id,
                "sample_id": sample_id(paradigm, problem_id, 0),
                "problem_id": problem_id,
                "set": f"generated_{paradigm}",
                "paradigm": paradigm,
                "family": family,
                "spec": [objective, json.loads(constraints)],
                "messages": _messages(paradigm, user),
            }
        )
    return rows


def held_out_prompts(rows: list[dict], per_family: int | None = None, seed: int = 0) -> list[dict]:
    """Prepare frozen tasks; a limited sample prefers matched problem IDs across paradigms."""
    generated = [row for row in rows if row["source"] == "generated"]
    if per_family is not None:
        paradigms_by_id: dict[tuple[str, str], set[str]] = {}
        for row in generated:
            paradigms_by_id.setdefault((row["family"], row["problem_id"]), set()).add(row["paradigm"])
        generated.sort(
            key=lambda row: (
                -len(paradigms_by_id[row["family"], row["problem_id"]]),
                sha256(f"{seed}:{row['problem_id']}".encode()).digest(),
                row["paradigm"],
                row["variant"],
            )
        )
        selected = []
        counts: Counter[tuple[str, str]] = Counter()
        taken = set()
        for row in generated:
            family = row["family"], row["paradigm"]
            identity = (*family, row["problem_id"])
            if identity not in taken and counts[family] < per_family:
                selected.append(row)
                taken.add(identity)
                counts[family] += 1
        generated = selected
    return [
        {
            "id": f"{row['problem_id']}/{row['variant']}",
            "sample_id": sample_id(row["paradigm"], row["problem_id"], row["variant"]),
            "problem_id": row["problem_id"],
            "set": f"held_out_{row['paradigm']}",
            "paradigm": row["paradigm"],
            "family": row["family"],
            "spec": [row["objective"], row["constraints"]],
            "instances": row["instances"],
            "messages": [row["prompt"][0], *fewshot_messages(row["paradigm"]), *row["prompt"][1:]],
        }
        for row in generated
    ]


def score_benchmark(code: str, answer: float) -> str:
    """Compare the code's returned objective to the benchmark's labeled optimum."""
    run = run_candidate(code, [{}])
    if run.error == WHOLE_RUN_TIMEOUT or (run.results and "timeout" in run.results[0]):
        return UNVERIFIED
    if run.error is not None or len(run.results) != 1 or "ok" not in run.results[0]:
        return FAILED
    out = run.results[0]["ok"]
    if not isinstance(out, dict):
        return FAILED
    try:
        objective = float(out.get("objective"))
    except (TypeError, ValueError):
        return FAILED
    return PASSED if out.get("status") == OPTIMAL and matches_answer(objective, answer) else FAILED


def score(
    prompts: list[dict], answers: dict[tuple[str, str, str], str], con: duckdb.DuckDBPyConnection | None = None
) -> dict[str, dict[str, int]]:
    """Count passed, failed and unverified outcomes for each prompt set."""
    totals: dict[str, dict[str, int]] = {}
    for row in prompts:
        code = extract_code(answers.get(prompt_key(row), ""), row["paradigm"])
        if "answer" in row and row["answer"] is None:
            outcome = UNVERIFIED
        elif code is None:
            outcome = FAILED
        elif "answer" in row:
            outcome = score_benchmark(code, row["answer"])
        else:
            family = row["family"]
            spec = Spec(row["spec"][0], tuple(row["spec"][1]))
            if "instances" in row:
                instances = tuple(
                    Instance(item["data"], Result(item["status"], item["true_optimum"], None))
                    for item in row["instances"]
                )
                if not instances:
                    raise ValueError(f"No scoring instances for {prompt_key(row)}")
            else:
                if con is None:
                    raise ValueError("Legacy generated prompts require the project database")
                instances = get_instances(con, row["id"])
            outcome = score_candidate(family, spec, instances, code).outcome
        counts = totals.setdefault(row["set"], {PASSED: 0, FAILED: 0, UNVERIFIED: 0})
        counts[outcome] += 1
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the prompt set")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--per-benchmark", type=int, default=25)
    build.add_argument("--per-family", type=int, default=5, help="problems per family and paradigm")
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--held-out", type=Path, help="use frozen heldout.jsonl tasks from the SFT export")
    build.add_argument("--all-held-out", action="store_true", help="include every frozen problem and wording")
    scoring = sub.add_parser("score", help="score answer files, one per model")
    scoring.add_argument("--prompts", type=Path, required=True)
    scoring.add_argument("answers", type=Path, nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "build":
        if args.all_held_out and args.held_out is None:
            parser.error("--all-held-out requires --held-out")
        rows = []
        use_live_generated = args.held_out is None and args.per_family > 0
        if args.per_benchmark > 0 or use_live_generated:
            with open_read_only(data_root() / "formulation.duckdb") as con:
                if args.per_benchmark > 0:
                    rows += benchmark_prompts(con, args.per_benchmark, args.seed)
                if use_live_generated:
                    for paradigm in ("milp", "cp"):
                        rows += generated_prompts(con, paradigm, args.per_family, args.seed)
        if args.held_out is not None:
            frozen = list(map(json.loads, args.held_out.read_text().splitlines()))
            rows += held_out_prompts(frozen, None if args.all_held_out else args.per_family, args.seed)
        if not rows:
            raise ValueError("No prompts matched the requested sources")
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        logger.info("wrote %d prompts to %s", len(rows), args.out)
        return

    prompts = list(map(json.loads, args.prompts.read_text().splitlines()))
    if not prompts:
        raise ValueError("Prompt file is empty")
    needs_db = any("instances" not in row and "answer" not in row for row in prompts)
    with open_read_only(data_root() / "formulation.duckdb") if needs_db else nullcontext() as con:
        for path in args.answers:
            answers = index_answers(prompts, list(map(json.loads, path.read_text().splitlines())))
            totals = score(prompts, answers, con)
            line = ", ".join(
                f"{name} {counts[PASSED]}/{sum(counts.values())} ({counts[UNVERIFIED]} unverified)"
                for name, counts in sorted(totals.items())
            )
            passed = sum(counts[PASSED] for counts in totals.values())
            unverified = sum(counts[UNVERIFIED] for counts in totals.values())
            total = len(prompts)
            logger.info(
                "%s: %d/%d (%.1f%%, %d unverified) | %s",
                path.stem,
                passed,
                total,
                100 * passed / total,
                unverified,
                line,
            )


if __name__ == "__main__":
    main()
