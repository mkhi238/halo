"""Candidate formulations: an LLM writes `solve(data)` in a requested paradigm from a description; the sandbox scores it."""

import argparse
import json
import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import duckdb
import yaml

from src.data.formulate.response_format import LIBRARY_RULES as LIBRARY_RULES
from src.data.formulate.response_format import SYSTEM_PROMPT as SYSTEM_PROMPT
from src.data.formulate.response_format import extract_code as extract_code
from src.data.formulate.score_candidate import FAILED, run_candidate, score_candidate
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Spec
from src.data.llm.llm import BudgetExceeded, ProviderError, chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.paradigms import PARADIGMS, Paradigm
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, get_instances
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.store import connect

logger = logging.getLogger(__name__)

PROVIDER = "nebius"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MAX_TOKENS = 2500
TEMPERATURE = 0.2
FEWSHOT_DIR = Path(__file__).with_name("fewshot")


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


def build_request(paradigm: Paradigm, description: str, solution_text: str) -> str:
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
            {
                "role": "user",
                "content": build_request(paradigm, example["description"].strip(), example["solution_format"]),
            }
        )
        messages.append({"role": "assistant", "content": example["answer"].strip()})
    return messages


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
    messages.append({"role": "user", "content": build_request(paradigm, description, family.solution_text)})
    candidates = []
    for attempt in range(2):
        try:
            reply = chat(
                PROVIDER, MODEL, messages, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, purpose="formulate"
            )
        except (ProviderError, BudgetExceeded):
            if not candidates:
                raise
            logger.exception("%s v%d: repair attempt not made", problem_id, variant)
            break
        code = extract_code(reply.text, paradigm)
        if code is None:
            outcome, reason, code = FAILED, "answer not in the required format", reply.text
        else:
            verdict = score_candidate(family_name, spec, instances, code)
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
                "content": (
                    f"Running your model failed: {reason}\nAn objective better than the expected one means your "
                    "model allows solutions that break a rule: check each rule of the statement against your "
                    "constraints. Fix the model and answer in the same format."
                ),
            },
        ]
    return candidates


def _pending(con: duckdb.DuckDBPyConnection, paradigm: Paradigm, limit: int) -> list[tuple]:
    return con.execute(
        """
        SELECT d.problem_id, d.variant, d.text, p.family, p.objective, p.constraints
        FROM problem_samples.descriptions d
        JOIN problem_frameworks.problems p USING (problem_id)
        WHERE p.source = 'generated' AND list_contains(?, p.family) AND NOT EXISTS (
            SELECT 1 FROM problem_samples.candidates c WHERE c.problem_id = d.problem_id AND c.variant = d.variant AND c.paradigm = ?
        )
        ORDER BY d.problem_id, d.variant
        LIMIT ?
        """,
        [[name for name, info in FAMILIES.items() if paradigm in info.paradigms], paradigm, limit],
    ).fetchall()


def _write(con: duckdb.DuckDBPyConnection, paradigm: Paradigm, candidate: Candidate) -> None:
    con.execute(
        "INSERT INTO problem_samples.candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            f"{paradigm}/{candidate.problem_id}-v{candidate.variant}-a{candidate.attempt}",
            candidate.problem_id,
            candidate.variant,
            paradigm,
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
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        pending = _pending(con, paradigm, limit)
        if not pending:
            return counts
        module = {"milp": "scipy.optimize", "cp": "ortools.sat.python.cp_model", "maxsat": "pysat.examples.rc2"}
        probe = run_candidate(f"import {module[paradigm]}\ndef solve(data): return True", [{}])
        if probe.error or probe.results != [{"ok": True}]:
            raise RuntimeError(
                f"Cannot start the {paradigm} solver in the candidate sandbox: {probe.error or probe.results}"
            )
        instances_by_problem = {pid: get_instances(con, pid) for pid in dict.fromkeys(row[0] for row in pending)}
        jobs = [
            (
                pid,
                variant,
                text,
                Spec(objective, tuple(json.loads(constraints))),
                family,
                instances_by_problem[pid],
            )
            for pid, variant, text, family, objective, constraints in pending
        ]
        labelled = {f"{job[0]} v{job[1]}": (paradigm, *job) for job in jobs}
        for candidates in run_jobs(formulate, labelled, workers):
            con.begin()
            try:
                for candidate in candidates:
                    _write(con, paradigm, candidate)
                con.commit()
            except Exception:
                con.rollback()
                raise
            final = candidates[-1]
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
