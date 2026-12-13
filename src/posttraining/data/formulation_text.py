"""Write the short markdown formulation of every chosen verified answer that has none; the code is never changed.

Run: python -m src.posttraining.data.formulation_text [--workers 16]
"""

import argparse
import json
import logging
from pathlib import Path

from src.data.formulate.response_format import FORMULATION_HEADINGS, extract_code
from src.data.llm.llm import Reply
from src.data.llm.llm_job_pool import run_jobs
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.store import connect
from src.data.story.describe import MODEL, PROVIDER, accepted_reply
from src.posttraining.data.final_set import NumberedPick, Pick, final_picks, numbered_picks

logger = logging.getLogger(__name__)

MAX_TOKENS = 700
REASONING_MAX_TOKENS = 900
TEMPERATURE = 0.3
SYSTEM_PROMPT = (
    "You document optimization models. Given a problem statement and the Python code that solves it, write the "
    "mathematical formulation that this code implements, in markdown, under 180 words, with exactly the headings "
    "**Variables**, **Objective**, **Constraints**. One bullet per variable family and per constraint, in short "
    "mathematical notation. Describe only what the code does. No code, no numeric results, no preamble."
)
REASONING_SYSTEM_PROMPT = (
    "You are an expert operations research modeler thinking through an optimization problem step by step before "
    "writing a formal model and solver code. Write a concise internal reasoning trace (150-320 words) in natural "
    "first-person scratchpad prose. Walk through: (1) decision variables and whether each is continuous, integer, "
    "or binary, (2) the exact objective direction and coefficients/units, (3) every constraint carefully (including "
    "how combinatorial or logical rules translate into the target paradigm, e.g., CP constraints vs MILP "
    "linearizations), and (4) a quick sanity check of bounds, indexing, and edge cases. "
    "Never mention any reference code, never copy Python code, never output <MODEL> or <PARADIGM> tags, and do "
    "not use markdown headings."
)


def text_flaws(text: str) -> dict:
    """What disqualifies a formulation text; empty values mean no flaw."""
    return {
        "missing headings": [h for h in FORMULATION_HEADINGS if h not in text],
        "code or answer tags": "```" in text or "<MODEL>" in text or "<PARADIGM>" in text,
    }


def reasoning_flaws(text: str) -> dict:
    """What disqualifies a CoT reasoning trace; empty values mean no flaw."""
    words = len(text.split())
    lower = text.lower()
    return {
        "too short": words < 60,
        "too long": words > 800,
        "code or tags": "```" in text or "<MODEL>" in text or "<PARADIGM>" in text or "**Variables**" in text,
        "mentions code": "the provided code" in lower or "given code" in lower or "reference code" in lower,
    }


def _write_text(pick: Pick | NumberedPick) -> tuple[Pick | NumberedPick, Reply] | None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Problem:\n{pick.description}\n\nCode:\n{pick.code}"},
    ]
    reply = accepted_reply(
        f"{pick.problem_id} {pick.paradigm}",
        messages,
        MAX_TOKENS,
        lambda text: text_flaws(text) | {"cut off": len(text.split()) > 400},
        temperature=TEMPERATURE,
        purpose="formulation_text",
    )
    return None if reply is None else (pick, reply)


def _write_reasoning(
    problem_id: str, paradigm: str, candidate_id: str, description: str, code: str
) -> tuple[str, str, str, Reply] | None:
    messages = [
        {"role": "system", "content": REASONING_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Target paradigm: {paradigm.upper()}\n\nProblem:\n{description}\n\n"
                f"Verified implementation (for grounding only — do NOT reference it in your reasoning):\n{code}"
            ),
        },
    ]
    reply = accepted_reply(
        f"cot:{problem_id}:{paradigm}",
        messages,
        REASONING_MAX_TOKENS,
        reasoning_flaws,
        temperature=TEMPERATURE,
        purpose="reasoning_trace",
    )
    return None if reply is None else (problem_id, paradigm, candidate_id, reply)


def write_pending(workers: int, mode: str = "data", pair_target: int = 0) -> tuple[int, int]:
    """Write the missing formulation texts; returns how many were written and how many are still missing."""
    with connect() as con:
        ensure_problem_samples(con)
        if mode == "native":
            picks, _ = numbered_picks(con, pair_target=pair_target)
            have = set(con.execute("SELECT problem_id, paradigm FROM problem_samples.formulation_texts").fetchall())
            pending = [p for p in picks if (p.problem_id, p.paradigm) not in have]
        else:
            picks, _ = final_picks(con)
            have = set(
                con.execute(
                    "SELECT problem_id, paradigm, candidate_id FROM problem_samples.formulation_texts"
                ).fetchall()
            )
            pending = [p for p in picks if (p.problem_id, p.paradigm, p.candidate_id) not in have]
        logger.info("%d of %d chosen answers need a formulation text", len(pending), len(picks))
        written = 0
        jobs = {f"{p.problem_id} {p.paradigm}": (p,) for p in pending}
        for result in run_jobs(_write_text, jobs, workers):
            if result is None:
                continue
            pick, reply = result
            con.execute(
                "INSERT OR REPLACE INTO problem_samples.formulation_texts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    pick.problem_id,
                    pick.paradigm,
                    pick.candidate_id,
                    f"{PROVIDER}/{MODEL}",
                    reply.text.strip(),
                    reply.tokens_in,
                    reply.tokens_out,
                    reply.cost_usd,
                ],
            )
            written += 1
    return written, len(pending) - written


def write_pending_reasoning(
    workers: int, pair_target: int = 0, outside_paths: tuple[Path, ...] = ()
) -> tuple[int, int]:
    """Write missing CoT reasoning traces into problem_samples.reasoning_traces for native + outside rows."""
    with connect() as con:
        ensure_problem_samples(con)
        picks, _ = numbered_picks(con, pair_target=pair_target)
        have = set(con.execute("SELECT problem_id, paradigm FROM problem_samples.reasoning_traces").fetchall())
        jobs: dict[str, tuple[str, str, str, str, str]] = {}
        for p in picks:
            if (p.problem_id, p.paradigm) not in have:
                jobs[f"{p.problem_id}:{p.paradigm}"] = (p.problem_id, p.paradigm, p.candidate_id, p.description, p.code)
        for path in outside_paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                raw = json.loads(line)
                pid = str(raw["problem_id"])
                par = str(raw.get("paradigm", "milp")).lower()
                if (pid, par) in have or f"{pid}:{par}" in jobs:
                    continue
                if "prompt" in raw and len(raw["prompt"]) >= 3:
                    desc = str(raw.get("description") or raw["prompt"][1]["content"].partition("\n\nRequested paradigm:")[0]).strip()
                    code = extract_code(raw["prompt"][2]["content"], par)
                else:
                    desc = str(raw.get("description", "")).strip()
                    code = raw.get("code")
                if desc and code:
                    jobs[f"{pid}:{par}"] = (pid, par, str(raw.get("sample_id", f"{par}/{pid}")), desc, code)
        logger.info("%d rows need a CoT reasoning trace", len(jobs))
        written = 0
        for result in run_jobs(_write_reasoning, jobs, workers):
            if result is None:
                continue
            pid, par, cid, reply = result
            con.execute(
                "INSERT OR REPLACE INTO problem_samples.reasoning_traces VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [pid, par, cid, f"{PROVIDER}/{MODEL}", reply.text.strip(), reply.tokens_in, reply.tokens_out, reply.cost_usd],
            )
            written += 1
    return written, len(jobs) - written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--mode", choices=("data", "native"), default="data")
    parser.add_argument("--pair-target", type=int, default=0)
    parser.add_argument("--reasoning", action="store_true", help="generate CoT reasoning traces instead of markdown")
    parser.add_argument("--outside-jsonl", type=Path, action="append", default=[])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.reasoning:
        written, missing = write_pending_reasoning(args.workers, args.pair_target, tuple(args.outside_jsonl))
    else:
        written, missing = write_pending(args.workers, args.mode, args.pair_target)
    logger.info("written %d, still missing %d", written, missing)


if __name__ == "__main__":
    main()
