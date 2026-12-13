"""Sample native-prose OptMATH-Train prompts for Offline GRPO rollout generation, excluding SFT and eval overlaps.

Run: python -m src.posttraining.grpo.build_grpo_prompts --out <prompts.jsonl> [--count 600] [--seed 999]
     [--exclude-jsonl <path>] [--max-question-chars 3000]
"""

import argparse
import json
import logging
import math
import random
import tempfile
from pathlib import Path

from src.data.formulate.response_format import SFT_SYSTEM_PROMPT, numbers_in_text_request, paradigm_agnostic_request
from src.data.generation.native_optmath import SOURCE, clean_question, load_done_ids
from src.data.store import data_root, database_path, open_read_only
from src.eval.benchmark_overlap import DescriptionIndex, benchmark_index

logger = logging.getLogger(__name__)

DEFAULT_COUNT = 600
DEFAULT_SEED = 999
DEFAULT_MAX_QUESTION_CHARS = 3000
DEFAULT_MAX_JACCARD = 0.45


def prompt_row(row_id: int, question: str, answer: float, target_paradigm: str | None = "milp", agnostic: bool = True) -> dict:
    """Format one eligible OptMATH-Train problem for both vllm_answers.py and build_grpo_dataset.py."""
    user_text = (
        paradigm_agnostic_request(question, target_paradigm=target_paradigm)
        if agnostic
        else numbers_in_text_request(target_paradigm or "milp", question)
    )
    return {
        "problem_id": f"{SOURCE}-{row_id}",
        "paradigm": target_paradigm or "any",
        "source": SOURCE,
        "true_optimum": answer,
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
    }


def collect_grpo_prompts(
    source_path: Path,
    index: DescriptionIndex,
    excluded_ids: set[str],
    max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    open_choice_every: int = 0,
) -> tuple[list[dict], dict[str, int]]:
    """Scan OptMATH-Train, removing excluded IDs, invalid/oversized/duplicate rows, and benchmark overlaps."""
    stats = {
        "scanned": 0,
        "excluded_id": 0,
        "invalid": 0,
        "too_long": 0,
        "benchmark_overlap": 0,
        "jaccard_overlap": 0,
        "duplicate_question": 0,
        "eligible": 0,
    }
    seen_questions: set[str] = set()
    eligible: list[dict] = []
    with source_path.open(encoding="utf-8") as handle:
        for row_id, line in enumerate(handle):
            if not line.strip():
                continue
            stats["scanned"] += 1
            problem_id = f"{SOURCE}-{row_id}"
            if problem_id in excluded_ids:
                stats["excluded_id"] += 1
                continue
            raw = json.loads(line)
            raw_input = raw.get("input")
            if not isinstance(raw_input, str):
                stats["invalid"] += 1
                continue
            try:
                answer = float(raw.get("answer"))
            except (TypeError, ValueError):
                stats["invalid"] += 1
                continue
            if not math.isfinite(answer):
                stats["invalid"] += 1
                continue
            question = clean_question(raw_input)
            if not question:
                stats["invalid"] += 1
                continue
            if len(question) > max_question_chars:
                stats["too_long"] += 1
                continue
            if question in seen_questions:
                stats["duplicate_question"] += 1
                continue
            if index.find(question) or index.find(raw_input):
                stats["benchmark_overlap"] += 1
                continue
            if max_jaccard < 1.0 and index.find_word_overlap(question, min_jaccard=max_jaccard):
                stats["jaccard_overlap"] += 1
                continue
            seen_questions.add(question)
            target = None if (open_choice_every > 0 and len(eligible) % open_choice_every == 0) else "milp"
            eligible.append(prompt_row(row_id, question, answer, target_paradigm=target, agnostic=True))
            stats["eligible"] += 1
    return eligible, stats


def sample_grpo_prompts(eligible: list[dict], count: int, seed: int) -> list[dict]:
    """Deterministically sample up to `count` eligible GRPO prompt rows."""
    if count <= 0:
        raise ValueError(f"count must be > 0, got {count}")
    rng = random.Random(seed)
    return rng.sample(eligible, min(count, len(eligible)))


def build_grpo_prompts(
    source_path: Path,
    db_path: Path,
    out_path: Path,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    exclude_paths: tuple[Path, ...] = (),
    max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS,
) -> dict[str, int]:
    """Build and write a deduplicated native-prose GRPO prompt JSONL and return its audit stats."""
    if out_path.exists():
        raise FileExistsError(f"output file already exists: {out_path}")
    excluded_ids: set[str] = set()
    for path in exclude_paths:
        if path.exists():
            excluded_ids |= load_done_ids(path)
    with open_read_only(db_path) as con:
        index, _ = benchmark_index(con)
    eligible, stats = collect_grpo_prompts(source_path, index, excluded_ids, max_question_chars)
    chosen = sample_grpo_prompts(eligible, count, seed)
    stats["excluded_ids_loaded"] = len(excluded_ids)
    stats["sampled"] = len(chosen)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=out_path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen)
        staged = Path(tmp.name)
    staged.replace(out_path)
    return stats


def main() -> None:
    default_exclude = data_root() / "exports" / "outside" / f"{SOURCE}.jsonl"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=data_root() / "raw" / "optmath_train" / "OptMATH-Train.jsonl")
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        help="JSONL of problem_ids to exclude (repeatable; defaults to exports/outside/native_optmath.jsonl)",
    )
    parser.add_argument("--max-question-chars", type=int, default=DEFAULT_MAX_QUESTION_CHARS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    excludes = tuple(args.exclude_jsonl) if args.exclude_jsonl else (default_exclude,)
    stats = build_grpo_prompts(
        args.source,
        args.db,
        args.out,
        count=args.count,
        seed=args.seed,
        exclude_paths=excludes,
        max_question_chars=args.max_question_chars,
    )
    logger.info("%s", json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
