"""Export evaluation data and score MILP answers from a model server or a saved file."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from src.data.formulate.response_format import SYSTEM_PROMPT, extract_any_code, extract_code, numbers_in_text_request
from src.data.formulate.score_candidate import FAILED, PASSED, REJECTED, UNVERIFIED, WHOLE_RUN_TIMEOUT, run_candidate

if TYPE_CHECKING:
    import duckdb

logger = logging.getLogger(__name__)

EVAL_SCHEMA = "eval"
RELATIVE_TOLERANCE = 1e-4
GRADE_WORKERS = 4


def export_eval(con: duckdb.DuckDBPyConnection, out_path: Path) -> int:
    """Write every problem of every eval table as one jsonl row {problem_id, source, description, answer, problem_type}."""
    tables = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = ? ORDER BY 1", [EVAL_SCHEMA]
        ).fetchall()
    ]
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for table in tables:
            for problem_id, description, answer, problem_type in con.execute(
                f"SELECT problem_id, description, answer, problem_type FROM {EVAL_SCHEMA}.{table} ORDER BY problem_id"
            ).fetchall():
                handle.write(
                    json.dumps(
                        {
                            "problem_id": problem_id,
                            "source": table,
                            "description": description,
                            "answer": answer,
                            "problem_type": problem_type,
                        }
                    )
                    + "\n"
                )
                count += 1
    return count


def matches_answer(objective: float, answer: float) -> bool:
    """Whether an objective equals a stored answer up to the rounding the benchmarks store answers with."""
    return abs(objective - answer) <= RELATIVE_TOLERANCE * max(1.0, abs(answer))


def score_answer(
    text: str, description: str, answer: float, paradigm: str = "milp"
) -> tuple[str, str | None, str | None]:
    """Score one model answer against the stored optimum; returns (outcome, reason, code)."""
    if paradigm == "any":
        extracted = extract_any_code(text)
        code = extracted[1] if extracted is not None else None
    else:
        code = extract_code(text, paradigm)
    if code is None:
        expected = "MILP or CP" if paradigm == "any" else paradigm.upper()
        return FAILED, f"answer not in the required {expected} format", None
    run = run_candidate(code, [{"question": description}])
    if run.error is not None:
        # The code filter is hygiene, not a semantic check, so a rejected answer is unproven rather than wrong.
        unproven = run.error == WHOLE_RUN_TIMEOUT or run.error.startswith(REJECTED)
        return UNVERIFIED if unproven else FAILED, run.error[:1500], code
    if len(run.results) != 1:
        return FAILED, f"expected 1 result, got {len(run.results)}", code
    result = run.results[0]
    if "timeout" in result:
        return UNVERIFIED, "timeout", code
    if "error" in result:
        return FAILED, f"error: {result['error']}", code
    out = result.get("ok")
    if not isinstance(out, dict) or out.get("status") != "optimal":
        return FAILED, f"bad return value: {str(out)[:200]}", code
    try:
        objective = float(out.get("objective"))
    except (TypeError, ValueError):
        return FAILED, f"objective not a number: {out.get('objective')!r}", code
    if not matches_answer(objective, answer):
        return FAILED, f"objective {objective}, expected {answer}", code
    return PASSED, None, code


def load_problems(data_path: Path, limit: int | None) -> list[dict]:
    if limit is not None and limit < 1:
        raise ValueError("Problem limit must be positive")
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Evaluation data file is empty")
    if len({row["problem_id"] for row in rows}) != len(rows):
        raise ValueError("Evaluation data contains duplicate problem IDs")
    return rows[:limit]


def _grade(problem: dict, text: str | None) -> tuple[str, str | None]:
    if problem["answer"] is None:
        return UNVERIFIED, "no stored answer"
    if text is None:
        return UNVERIFIED, "no answer"
    outcome, reason, _ = score_answer(text, problem["description"], float(problem["answer"]))
    return outcome, reason


def run_eval(
    data_path: Path, answers_path: Path, out_path: Path, limit: int | None, workers: int = GRADE_WORKERS
) -> dict[str, dict[str, int]]:
    """Score every answered problem; write per-problem verdicts and return per-source outcome counts."""
    if len({path.resolve() for path in (data_path, answers_path, out_path)}) != 3:
        raise ValueError("Data, answer, and result files must use distinct paths")
    problems = load_problems(data_path, limit)
    answer_rows = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = {row["problem_id"]: row["text"] for row in answer_rows}
    if len(answers) != len(answer_rows):
        raise ValueError("Answer file contains duplicate problem IDs")
    summary: dict[str, dict[str, int]] = {}
    with out_path.open("w", encoding="utf-8") as handle, ThreadPoolExecutor(workers) as pool:
        verdicts = pool.map(lambda problem: _grade(problem, answers.get(problem["problem_id"])), problems)
        for problem, (outcome, reason) in zip(problems, verdicts, strict=True):
            handle.write(json.dumps({**problem, "outcome": outcome, "reason": reason}) + "\n")
            counts = summary.setdefault(problem["source"], {})
            counts[outcome] = counts.get(outcome, 0) + 1
            logger.info("%s: %s %s", problem["problem_id"], outcome, reason or "")
    return summary


def request_answer(client: httpx.Client, model: str, seed: int, max_tokens: int, problem: dict) -> dict:
    """Request one deterministic MILP completion without sending benchmark answer fields."""
    task = numbers_in_text_request("milp", problem["description"])
    response = client.post(
        "chat/completions",
        json={
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}],
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": max_tokens,
        },
    )
    response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"]
    if not isinstance(answer, str):
        raise ValueError(f"Model endpoint returned no text for {problem['problem_id']}")
    return {"problem_id": problem["problem_id"], "text": answer}


def run_model(args: argparse.Namespace) -> dict[str, dict[str, int]]:
    """Generate and score from an already running OpenAI-compatible model server."""
    if len({p.resolve() for p in (args.data, args.answers, args.out)}) != 3:
        raise ValueError("Data, answer, and result files must use distinct paths")
    if args.max_tokens < 1:
        raise ValueError("Maximum completion tokens must be positive")
    problems = load_problems(args.data, args.limit)
    with (
        httpx.Client(base_url=args.endpoint, timeout=600.0) as client,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        args.answers.open("w", encoding="utf-8") as answers,
    ):
        request = partial(request_answer, client, args.model, args.seed, args.max_tokens)
        for row in pool.map(request, (problem for problem in problems if problem["answer"] is not None)):
            answers.write(json.dumps(row) + "\n")
    return run_eval(args.data, args.answers, args.out, args.limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="write the eval schema to a jsonl data file")
    export.add_argument("--out", required=True, type=Path, help="eval_data.jsonl path")
    run = sub.add_parser("run", help="score an answers file against the eval data file")
    run.add_argument("--data", required=True, type=Path)
    run.add_argument("--answers", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path, help="results.jsonl path")
    run.add_argument("--limit", type=int)
    run.add_argument("--workers", type=int, default=GRADE_WORKERS, help="answers graded at once")
    model = sub.add_parser("model", help="generate and score using a running OpenAI-compatible server")
    model.add_argument("--model", required=True)
    model.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/")
    model.add_argument("--data", required=True, type=Path)
    model.add_argument("--answers", required=True, type=Path)
    model.add_argument("--out", required=True, type=Path)
    model.add_argument("--limit", type=int)
    model.add_argument("--seed", type=int, default=0)
    model.add_argument("--max-tokens", type=int, default=8192)
    model.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "export":
        from src.data.store import connect  # noqa: PLC0415

        with connect() as con:
            count = export_eval(con, args.out)
        logger.info("exported %d eval problems to %s", count, args.out)
    else:
        summary = (
            run_model(args)
            if args.command == "model"
            else run_eval(args.data, args.answers, args.out, args.limit, args.workers)
        )
        total: dict[str, int] = {}
        for counts in summary.values():
            for outcome, n in counts.items():
                total[outcome] = total.get(outcome, 0) + n
        logger.info("summary per source: %s", json.dumps(summary, sort_keys=True))
        logger.info("total: %s", json.dumps(total, sort_keys=True))


if __name__ == "__main__":
    main()
