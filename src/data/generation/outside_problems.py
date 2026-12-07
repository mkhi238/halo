"""OptMATH-Train problems rewritten into the data-dict format and kept when generated code reproduces the stated optimum."""

import argparse
import json
import logging
import math
import random
import re

from src.data.formulate.formulate import MAX_TOKENS, MODEL, PROVIDER, build_request, fewshot_messages
from src.data.formulate.response_format import SYSTEM_PROMPT, extract_code, format_answer
from src.data.formulate.score_candidate import run_candidate
from src.data.llm.llm import chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.store import data_root, database_path, open_read_only
from src.eval.benchmark_overlap import benchmark_index

logger = logging.getLogger(__name__)

SOURCE = "optmath_train"
MAX_QUESTION_CHARS = 2500
OBJECT_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
CONVERT_PROMPT = """Below is an optimization problem whose numbers are written into its text, with its optimal value.
Rewrite it as a problem statement whose numbers live in a Python dict `data` instead:
- Keep every rule and the objective exactly; add and drop nothing.
- Refer to each number by its exact key in backticks, like `cost[i]`, and say what it holds. No figures of the data \
may appear in the statement.
- End the statement with a section titled 'Data' listing each key and its meaning.
- `data` holds every number of the original (lists for indexed values, 0-based indices).
Reply with one JSON object and nothing else: {{"description": "...", "data": {{...}}, "solution_format": "return the \
solution as {{...}}"}}.

Optimal value: {answer}

{question}"""


def _numbers(value) -> list[float]:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    items = value.values() if isinstance(value, dict) else value
    return [n for item in items for n in _numbers(item)]


def parse_conversion(text: str) -> dict | None:
    """The conversion object when it has a statement, a non-empty data dict and a solution format, else None."""
    match = OBJECT_PATTERN.search(text)
    if match is None:
        return None
    try:
        converted = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(converted, dict) or not isinstance(converted.get("data"), dict) or not converted["data"]:
        return None
    if not all(isinstance(converted.get(k), str) and converted[k].strip() for k in ("description", "solution_format")):
        return None
    return converted


def leaks_data(description: str, data: dict) -> bool:
    """Whether a number of the data with two or more digits appears as a figure in the statement."""
    shown = {int(n) for n in re.findall(r"(?<![\w.])\d{2,}(?![\w.])", description)}
    return any(n == int(n) and int(n) in shown for n in _numbers(data) if abs(n) >= 10)


def matches_answer(result: dict, answer: float) -> bool:
    """Whether a sandbox result is optimal with the stated objective."""
    out = result.get("ok")
    if not isinstance(out, dict) or out.get("status") != "optimal":
        return False
    try:
        objective = float(out["objective"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(objective) and abs(objective - answer) <= 1e-6 * (abs(answer) + 1)


def convert_row(row_id: int, question: str, answer: float) -> dict | None:
    """One kept training row, or None when the conversion or its code fails to reproduce the answer."""
    reply = chat(
        PROVIDER,
        MODEL,
        [{"role": "user", "content": CONVERT_PROMPT.format(answer=answer, question=question)}],
        max_tokens=MAX_TOKENS,
        temperature=0.2,
        purpose="convert",
    )
    converted = parse_conversion(reply.text)
    if converted is None or leaks_data(converted["description"], converted["data"]):
        return None
    request = build_request("milp", converted["description"].strip(), converted["solution_format"].strip())
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *fewshot_messages("milp")]
    messages.append({"role": "user", "content": request})
    answer_reply = chat(PROVIDER, MODEL, messages, max_tokens=MAX_TOKENS, temperature=0.2, purpose="formulate_outside")
    code = extract_code(answer_reply.text, "milp")
    if code is None or "data[" not in code:
        return None
    run = run_candidate(code, [converted["data"]])
    if run.error is not None or len(run.results) != 1 or not matches_answer(run.results[0], answer):
        return None
    return {
        "sample_id": f"milp/{SOURCE}/{row_id}",
        "problem_id": f"{SOURCE}-{row_id}",
        "variant": 0,
        "paradigm": "milp",
        "family": SOURCE,
        "source": SOURCE,
        "description": converted["description"].strip(),
        "prompt": [
            *messages[:1],
            {"role": "user", "content": request},
            {"role": "assistant", "content": format_answer("milp", code)},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    source = data_root() / "raw" / "optmath_train" / "OptMATH-Train.jsonl"
    out_path = data_root() / "exports" / "outside" / f"{SOURCE}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["problem_id"] for line in out_path.open()} if out_path.exists() else set()
    rng = random.Random(args.seed)
    jobs = {}
    with source.open() as handle:
        for row_id, line in enumerate(handle):
            if len(line) > 2 * MAX_QUESTION_CHARS or f"{SOURCE}-{row_id}" in done or rng.random() > 0.02:
                continue
            row = json.loads(line)
            try:
                answer = float(row["answer"])
            except (TypeError, ValueError):
                continue
            if len(row["input"]) <= MAX_QUESTION_CHARS and math.isfinite(answer):
                jobs[f"{SOURCE}-{row_id}"] = (row_id, row["input"], answer)
    jobs = dict(rng.sample(list(jobs.items()), min(args.count, len(jobs))))
    with open_read_only(database_path()) as con:
        index, _ = benchmark_index(con)
    kept = overlapping = 0
    with out_path.open("a") as out:
        for row in run_jobs(convert_row, jobs, args.workers):
            if row is None:
                continue
            if index.find(row["description"]):
                overlapping += 1
                continue
            out.write(json.dumps(row) + "\n")
            kept += 1
    logger.info("tried %d, kept %d, dropped %d for benchmark overlap", len(jobs), kept, overlapping)


if __name__ == "__main__":
    main()
