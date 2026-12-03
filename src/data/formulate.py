"""Candidate formulations: an LLM writes `solve(data)` in a requested paradigm from a description; the sandbox scores it."""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import duckdb
import yaml

from src.data.families import FAMILIES
from src.data.families.base import Instance, Result, Spec
from src.data.llm import chat
from src.data.problem_store import PARADIGMS, Paradigm, ensure_paradigm_schema
from src.data.solve import FAILED, score_candidate
from src.data.store import connect

logger = logging.getLogger(__name__)

PROVIDER = "nebius"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MAX_TOKENS = 2500
TEMPERATURE = 0.2
FEWSHOT_DIR = Path(__file__).with_name("fewshot")
LIBRARY_RULES = {
    "milp": "Write a MILP with numpy and scipy.optimize.milp (HiGHS) only; no other solver or modeling library.",
    "cp": "Write a constraint program with ortools.sat.python.cp_model (CP-SAT) only.",
    "maxsat": (
        "Write a weighted MaxSAT model with pysat only (pysat.formula.WCNF solved by pysat.examples.rc2.RC2; "
        "pysat.card or pysat.pb encodings when needed): hard clauses for the rules, weighted soft clauses for the "
        "objective."
    ),
}
SYSTEM_PROMPT = (
    "You are an expert in optimization modeling. Given a problem statement, you write a Python function "
    "`solve(data)` that builds an exact model of the problem in the requested paradigm, solves it, and returns "
    '{"status": "optimal" or "infeasible", "objective": the optimal objective value or None, '
    '"solution": the solution in the requested format or None}. '
    "Answer with <PARADIGM>NAME</PARADIGM> followed by <MODEL>the complete Python code</MODEL> and nothing else."
)
ANSWER_PATTERN = re.compile(r"<PARADIGM>\s*(\w+)\s*</PARADIGM>\s*<MODEL>(.*?)</MODEL>", re.DOTALL)


@dataclass(frozen=True)
class Candidate:
    problem_id: str
    variant: int
    attempt: int
    code: str
    outcome: str
    reason: str | None
    tokens_in: int
    tokens_out: int
    cost_usd: float


def _request(paradigm: Paradigm, description: str, solution_text: str) -> str:
    return (
        f"{description}\n\nRequested paradigm: {paradigm.upper()}. {LIBRARY_RULES[paradigm]}\n"
        f"The function receives the data as a dict with exactly the keys named above; {solution_text}."
    )


@cache
def fewshot_messages(paradigm: Paradigm) -> list[dict[str, str]]:
    """The paradigm's hand-written examples as alternating user/assistant turns."""
    examples = yaml.safe_load((FEWSHOT_DIR / f"{paradigm}.yaml").read_text())
    messages = []
    for example in examples:
        messages.append(
            {"role": "user", "content": _request(paradigm, example["description"].strip(), example["solution_format"])}
        )
        messages.append({"role": "assistant", "content": example["answer"].strip()})
    return messages


def extract_code(text: str, paradigm: Paradigm) -> str | None:
    """The code of the answer, or None when the answer is malformed or names another paradigm."""
    match = ANSWER_PATTERN.search(text)
    if match is None or match.group(1).lower() != paradigm:
        return None
    return re.sub(r"^```\w*\n|```\s*$", "", match.group(2).strip()).strip()


def formulate(
    paradigm: Paradigm,
    problem_id: str,
    variant: int,
    description: str,
    spec: Spec,
    family_name: str,
    instances: tuple[Instance, ...],
) -> list[Candidate]:
    """One attempt plus one repair attempt when the first fails; every attempt is returned for the record."""
    family = FAMILIES[family_name]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *fewshot_messages(paradigm)]
    messages.append({"role": "user", "content": _request(paradigm, description, family.solution_text)})
    candidates = []
    for attempt in range(2):
        reply = chat(PROVIDER, MODEL, messages, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, purpose="formulate")
        code = extract_code(reply.text, paradigm)
        if code is None:
            outcome, reason, code = FAILED, "answer not in the required format", reply.text
        else:
            verdict = score_candidate(family, spec, instances, code)
            outcome, reason = verdict.outcome, verdict.reason
        candidates.append(
            Candidate(
                problem_id, variant, attempt, code, outcome, reason, reply.tokens_in, reply.tokens_out, reply.cost_usd
            )
        )
        if outcome != FAILED:
            break
        messages += [
            {"role": "assistant", "content": reply.text},
            {
                "role": "user",
                "content": f"Running your model failed: {reason}\nFix the model and answer in the same format.",
            },
        ]
    return candidates


def _pending(con: duckdb.DuckDBPyConnection, paradigm: str, limit: int) -> list[tuple]:
    return con.execute(
        f"""
        SELECT d.problem_id, d.variant, d.text, p.family, p.objective, p.constraints
        FROM {paradigm}.descriptions d
        JOIN {paradigm}.problems p USING (problem_id)
        WHERE NOT EXISTS (
            SELECT 1 FROM {paradigm}.candidates c WHERE c.problem_id = d.problem_id AND c.variant = d.variant
        )
        ORDER BY d.problem_id, d.variant
        LIMIT ?
        """,
        [limit],
    ).fetchall()


def _instances(con: duckdb.DuckDBPyConnection, paradigm: str, problem_id: str) -> tuple[Instance, ...]:
    rows = con.execute(
        f"SELECT data, status, true_optimum FROM {paradigm}.instances WHERE problem_id = ? ORDER BY instance_id",
        [problem_id],
    ).fetchall()
    return tuple(Instance(json.loads(data), Result(status, optimum, None)) for data, status, optimum in rows)


def _write(con: duckdb.DuckDBPyConnection, paradigm: str, candidate: Candidate) -> None:
    con.execute(
        f"INSERT INTO {paradigm}.candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            f"{candidate.problem_id}-v{candidate.variant}-a{candidate.attempt}",
            candidate.problem_id,
            candidate.variant,
            candidate.attempt,
            f"{PROVIDER}/{MODEL}",
            candidate.code,
            candidate.outcome,
            candidate.reason,
            candidate.tokens_in,
            candidate.tokens_out,
            candidate.cost_usd,
        ],
    )


def formulate_pending(paradigm: Paradigm, limit: int, workers: int) -> dict[str, int]:
    """Formulate every described problem variant that has no candidate yet; returns counts per outcome."""
    counts: dict[str, int] = {}
    with connect() as con:
        ensure_paradigm_schema(con, paradigm)
        jobs = [
            (
                pid,
                variant,
                text,
                Spec(objective, tuple(json.loads(constraints))),
                family,
                _instances(con, paradigm, pid),
            )
            for pid, variant, text, family, objective, constraints in _pending(con, paradigm, limit)
        ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(formulate, paradigm, pid, v, text, spec, fam, inst)
                for pid, v, text, spec, fam, inst in jobs
            ]
            for future in as_completed(futures):
                for candidate in future.result():
                    _write(con, paradigm, candidate)
                final = future.result()[-1]
                counts[final.outcome] = counts.get(final.outcome, 0) + 1
                logger.info("%s v%d: %s %s", final.problem_id, final.variant, final.outcome, final.reason or "")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paradigm", choices=PARADIGMS, required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("outcomes: %s", formulate_pending(args.paradigm, args.limit, args.workers))


if __name__ == "__main__":
    main()
