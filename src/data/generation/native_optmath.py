"""Translate OptMATH-Train problems in their native wording from gurobipy into verified scipy.optimize.milp SFT rows."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
from pathlib import Path

from src.data.formulate.response_format import (
    SFT_SYSTEM_PROMPT,
    extract_code,
    format_answer,
    milp_code_flaw,
    numbers_in_text_flaw,
    numbers_in_text_request,
    without_solution,
)
from src.data.formulate.score_candidate import run_candidate
from src.data.llm.llm import OPENROUTER_TEACHER, chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.store import data_root, database_path, open_read_only
from src.eval.benchmark_overlap import DescriptionIndex, benchmark_index
from src.posttraining.data.formulation_text import text_flaws

logger = logging.getLogger(__name__)

SOURCE = "native_optmath"
DEFAULT_PROVIDER = "openrouter"
DEFAULT_MODEL = OPENROUTER_TEACHER
DEFAULT_MAX_QUESTION_CHARS = 4000
MAX_TOKENS = 4096
TEMPERATURE = 0.2
RELATIVE_TOLERANCE = 1e-4
QUESTION_PREFIX_RE = re.compile(r"^\s*#\s*Question:\s*", re.IGNORECASE)
GUROBI_NOTE_RE = re.compile(r"\n\s*#\s*Note:\s*.*$", re.DOTALL | re.IGNORECASE)

TRANSLATE_SYSTEM_PROMPT = (
    "You translate optimization formulations into clean scipy.optimize.milp Python code. "
    "Output a concise markdown formulation under 180 words with exactly the headings **Variables**, **Objective**, "
    "**Constraints** (no code fences or XML tags inside the markdown), followed by <PARADIGM>MILP</PARADIGM> and "
    "<MODEL>...</MODEL> containing complete Python code."
)
TRANSLATE_USER_TEMPLATE = """Translate the optimization problem and reference gurobipy solution below into our exact SFT target format.

Requirements for the markdown section (before <PARADIGM>):
- Include **Variables**, **Objective**, and **Constraints** headings in concise mathematical notation (under 180 words).
- Do not include code fences, `<MODEL>`, or `<PARADIGM>` inside the markdown section.

Requirements for `<MODEL>`:
- Import only `numpy` and `scipy.optimize` (`milp`, `LinearConstraint`, `Bounds`); never import `gurobipy` or `re`.
- Define `def solve(question):` opening with a detailed analysis docstring of at least 35 words explaining the variables, objective, and constraints.
- Never read or reassign `question`. Never create a literal `data = {{...}}` dictionary; define clean arrays/constants directly.
- Use `LinearConstraint(A, lb, ub)` with flat 1D numeric bounds (`-np.inf` for unbounded lower bounds, `np.inf` for unbounded upper bounds, never `[np.inf]` as a lower bound and never `[np.array(...)]`).
- Check `if not result.success: return {{"status": "infeasible", "objective": None, "solution": None}}`.
- Return `{{"status": "optimal", "objective": float(obj), "solution": None}}` without `round()` or `int()` on `result.fun` or `"objective"`.
- Reproduce the exact reference optimal value: {answer}

Problem statement:
{question}

Reference mathematical model and gurobipy solution:
{reference}"""


def clean_question(text: str) -> str:
    """Strip any leading '# Question:' header and trailing Gurobi '# Note:' block from an OptMATH-Train prompt."""
    text = QUESTION_PREFIX_RE.sub("", text)
    return GUROBI_NOTE_RE.sub("", text).strip()


def build_messages(question: str, reference: str, answer: float) -> list[dict[str, str]]:
    """Build teacher messages to translate one native OptMATH row to scipy.optimize.milp."""
    return [
        {"role": "system", "content": TRANSLATE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": TRANSLATE_USER_TEMPLATE.format(
                answer=answer, question=question.strip(), reference=reference.strip()
            ),
        },
    ]


def parse_and_validate(reply_text: str) -> tuple[str | None, str | None, str | None]:
    """Extract and validate (markdown, code); returns (markdown, code, None) or (None, None, reason)."""
    marker = "<PARADIGM>"
    pos = reply_text.find(marker)
    if pos < 0:
        return None, None, "missing <PARADIGM> tag"
    markdown = reply_text[:pos].strip()
    if not markdown:
        return None, None, "empty markdown formulation"
    flaws = {key: val for key, val in text_flaws(markdown).items() if val}
    if flaws:
        return None, None, f"markdown flaws: {flaws}"
    code = extract_code(reply_text[pos:], "milp")
    if code is None:
        return None, None, "missing valid MILP <MODEL> block"
    if "gurobipy" in code:
        return None, None, "code still references gurobipy"
    if "milp" not in code:
        return None, None, "code does not call scipy.optimize.milp"
    if "infeasible" not in code:
        return None, None, "code does not handle infeasible status"
    flaw = numbers_in_text_flaw(code)
    if flaw is not None:
        return None, None, flaw
    flaw = milp_code_flaw(code)
    if flaw is not None:
        return None, None, flaw
    try:
        code = without_solution(code)
    except ValueError as error:
        return None, None, str(error)
    return markdown, code, None


def matches_gold(result: dict, answer: float) -> bool:
    """Whether a sandbox run entry is optimal and matches the gold answer within eval tolerance."""
    out = result.get("ok")
    if not isinstance(out, dict) or out.get("status") != "optimal":
        return False
    try:
        objective = float(out["objective"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(objective) and abs(objective - answer) <= RELATIVE_TOLERANCE * (abs(answer) + 1.0)


def format_sft_row(row_id: int, question: str, markdown: str, code: str, answer: float) -> dict:
    """Package one verified native OptMATH translation in the exact SFT JSONL schema."""
    return {
        "sample_id": f"milp/{SOURCE}/{row_id}",
        "problem_id": f"{SOURCE}-{row_id}",
        "variant": 0,
        "paradigm": "milp",
        "family": SOURCE,
        "source": SOURCE,
        "numbers_in_text": True,
        "true_optimum": answer,
        "prompt": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": numbers_in_text_request("milp", question.strip())},
            {"role": "assistant", "content": f"{markdown.strip()}\n\n{format_answer('milp', code)}"},
        ],
    }


def collect_candidates(
    source_path: Path,
    index: DescriptionIndex,
    done: set[str],
    max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS,
) -> tuple[list[tuple[int, str, str, float]], dict[str, int]]:
    """Scan OptMATH-Train, dropping done, invalid, oversized, or benchmark-overlapping rows before any LLM call."""
    stats = {"scanned": 0, "done": 0, "invalid": 0, "too_long": 0, "overlap": 0, "eligible": 0}
    candidates: list[tuple[int, str, str, float]] = []
    with source_path.open(encoding="utf-8") as handle:
        for row_id, line in enumerate(handle):
            if not line.strip():
                continue
            stats["scanned"] += 1
            problem_id = f"{SOURCE}-{row_id}"
            if problem_id in done:
                stats["done"] += 1
                continue
            row = json.loads(line)
            raw_input = row.get("input")
            reference = row.get("output")
            if not isinstance(raw_input, str) or not isinstance(reference, str) or not reference.strip():
                stats["invalid"] += 1
                continue
            try:
                answer = float(row.get("answer"))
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
            if index.find(question) or index.find(raw_input):
                stats["overlap"] += 1
                continue
            candidates.append((row_id, question, reference, answer))
            stats["eligible"] += 1
    return candidates, stats


def translate_row(row_id: int, question: str, reference: str, answer: float, provider: str, model: str) -> dict | None:
    """Translate one row via LLM, check hygiene, verify against gold answer in sandbox, or return None."""
    reply = chat(
        provider,
        model,
        build_messages(question, reference, answer),
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        purpose=SOURCE,
    )
    markdown, code, flaw = parse_and_validate(reply.text)
    if flaw is not None or markdown is None or code is None:
        logger.debug("%s-%d rejected: %s", SOURCE, row_id, flaw)
        return None
    run = run_candidate(code, [{"question": question}])
    if run.error is not None or len(run.results) != 1 or not matches_gold(run.results[0], answer):
        logger.debug("%s-%d failed solver check", SOURCE, row_id)
        return None
    return format_sft_row(row_id, question, markdown, code, answer)


def load_done_ids(out_path: Path) -> set[str]:
    """Return problem_ids already written to the output file so runs are resumable."""
    if not out_path.exists():
        return set()
    return {
        json.loads(line)["problem_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000, help="number of eligible rows to attempt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", type=Path, default=data_root() / "raw" / "optmath_train" / "OptMATH-Train.jsonl")
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--out", type=Path, default=data_root() / "exports" / "outside" / f"{SOURCE}.jsonl")
    parser.add_argument("--max-question-chars", type=int, default=DEFAULT_MAX_QUESTION_CHARS)
    parser.add_argument(
        "--dry-run", action="store_true", help="audit eligible deduplicated count without calling LLMs"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with open_read_only(args.db) as con:
        index, benchmark_counts = benchmark_index(con)
    done = load_done_ids(args.out)
    candidates, stats = collect_candidates(args.source, index, done, args.max_question_chars)
    rng = random.Random(args.seed)
    chosen = rng.sample(candidates, min(args.count, len(candidates))) if args.count > 0 else []
    logger.info("benchmarks indexed: %s", json.dumps(benchmark_counts, sort_keys=True))
    logger.info("filter stats: %s, sampled=%d", json.dumps(stats, sort_keys=True), len(chosen))
    if args.dry_run:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = {
        f"{SOURCE}-{row_id}": (row_id, question, reference, answer, args.provider, args.model)
        for row_id, question, reference, answer in chosen
    }
    kept = 0
    with args.out.open("a", encoding="utf-8") as out_handle:
        for row in run_jobs(translate_row, jobs, args.workers):
            if row is None:
                continue
            out_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_handle.flush()
            kept += 1
    logger.info("attempted %d, kept %d verified rows in %s", len(jobs), kept, args.out)


if __name__ == "__main__":
    main()
