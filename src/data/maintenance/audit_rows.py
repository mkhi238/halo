"""Audit training rows with a stronger model: does the story state every rule (and number) of the true problem, does
the code model every rule, and does a written analysis agree with the code.

Run: python -m src.data.maintenance.audit_rows --numbered 40 --generic 60 --out <verdicts.jsonl>
"""

import argparse
import json
import logging
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import duckdb

from src.data.formulate.response_format import numbers_in_text_flaw
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Spec
from src.data.llm.llm import chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.store import database_path, open_read_only
from src.data.story.describe import problem_brief

logger = logging.getLogger(__name__)

PROVIDER = "nebius"
MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
MAX_TOKENS = 32000
CHECKS = ("story", "code", "analysis")
SYSTEM_PROMPT = (
    "You audit training examples for optimization modeling. You compare a problem statement and a Python "
    "formulation against the true problem they were generated from, and report every mismatch exactly. You do not "
    "solve the problem. Answer with one JSON object and nothing else."
)


def build_messages(row: dict) -> list[dict]:
    rule_lines = "\n".join(f"- {r}" for r in row["rules"])
    field_lines = "\n".join(f"- {f}" for f in row["fields"])
    numbers = (
        f"\nThe numbers of this instance (the statement must state them):\n{json.dumps(row['data'])}\n"
        if row["numbered"]
        else ""
    )
    analysis = (
        '"analysis": {"ok": true or false, "issues": [each place the docstring analysis describes a variable, '
        "index layout, objective or constraint differently from what the code builds]},"
        if row["numbered"]
        else ""
    )
    user = (
        f"TRUE PROBLEM (rules, objective first):\n{rule_lines}\n\nMeaning of each data key:\n{field_lines}\n{numbers}\n"
        f"STATEMENT shown to the model:\n{row['story']}\n\nFORMULATION written for it:\n```python\n{row['code']}\n```\n\n"
        "Check:\n"
        "1. story: does the statement state every rule of the true problem with the same meaning (direction, bounds, "
        "min/max, which items it covers), add no rule, and"
        + (" state every number correctly" if row["numbered"] else " name every data field")
        + "? Wording may differ.\n"
        "2. code: does the formulation model every rule of the true problem correctly (not merely reach the right "
        "objective)? List each rule it omits, weakens, strengthens or gets wrong.\n"
        + ("3. analysis: does the docstring analysis agree with the code?\n" if row["numbered"] else "")
        + '\nReply as JSON: {"story": {"ok": true or false, "issues": [...]}, '
        '"code": {"ok": true or false, "issues": [...]}, ' + analysis + ' "notes": "one short sentence"}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict | None:
    """The JSON object in a reply, or None when there is none or it lacks a check."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(verdict, dict) or any(
        not isinstance(verdict.get(c), dict) or not isinstance(verdict[c].get("ok"), bool) for c in CHECKS[:2]
    ):
        return None
    return verdict


def audit_row(row: dict) -> dict:
    reply = chat(PROVIDER, MODEL, build_messages(row), max_tokens=MAX_TOKENS, temperature=0.0, purpose="audit")
    verdict = parse_verdict(reply.text)
    return {
        "sample": row["sample"],
        "numbered": row["numbered"],
        "family": row["family"],
        "verdict": verdict,
        "raw": None if verdict else reply.text[-2000:],
        "finish_reason": reply.finish_reason,
        "cost_usd": reply.cost_usd,
    }


def _rows(con: duckdb.DuckDBPyConnection, numbered: int, generic: int) -> list[dict]:
    picked = con.execute(
        """
        SELECT 'numbered', d.problem_id, p.family, p.objective, p.constraints, d.data::VARCHAR, d.text, c.code
        FROM problem_samples.numbered_descriptions d
        JOIN problem_frameworks.problems p USING (problem_id)
        JOIN problem_samples.numbered_candidates c USING (problem_id)
        WHERE c.outcome = 'passed' AND c.paradigm = 'milp'
        QUALIFY row_number() OVER (PARTITION BY d.problem_id ORDER BY c.attempt) = 1
        ORDER BY hash(d.problem_id) LIMIT ?
        """,
        [numbered],
    ).fetchall()
    generic_rows = con.execute(
        """
        SELECT 'generic', p.problem_id || '/' || d.variant, p.family, p.objective, p.constraints,
               (SELECT any_value(i.data)::VARCHAR FROM problem_frameworks.instances i WHERE i.problem_id = p.problem_id),
               d.text, c.code
        FROM problem_samples.descriptions d
        JOIN problem_frameworks.problems p USING (problem_id)
        JOIN problem_samples.candidates c ON c.problem_id = d.problem_id AND c.variant = d.variant
        WHERE c.outcome = 'passed' AND c.paradigm = 'milp' AND p.split = 'train' AND p.source = 'generated'
        QUALIFY row_number() OVER (PARTITION BY p.problem_id ORDER BY d.variant, c.attempt) = 1
        ORDER BY hash(p.problem_id)
        """
    ).fetchall()
    by_family: dict[str, list[tuple]] = {}
    for row in generic_rows:
        by_family.setdefault(row[2], []).append(row)
    turns = zip_longest(*by_family.values())
    picked += [row for turn in turns for row in turn if row is not None][:generic]
    rows = []
    for kind, sample, family_name, objective, constraints, data, story, code in picked:
        keys = sorted(json.loads(data))
        rules, fields = problem_brief(FAMILIES[family_name], Spec(objective, tuple(json.loads(constraints))), keys)
        rows.append(
            {
                "sample": sample,
                "numbered": kind == "numbered",
                "family": family_name,
                "rules": rules,
                "fields": fields,
                "data": json.loads(data),
                "story": story,
                "code": code,
            }
        )
    return rows


def summarize(results: list[dict]) -> dict:
    """Per row kind: rows judged, rows each check failed, rows the judge gave no readable verdict, and form flaws."""
    summary: dict[str, Counter] = {}
    for result in results:
        counts = summary.setdefault("numbered" if result["numbered"] else "generic", Counter())
        counts["rows"] += 1
        verdict = result["verdict"]
        if verdict is None:
            counts["unjudged"] += 1
            continue
        for check in CHECKS:
            if isinstance(verdict.get(check), dict) and verdict[check].get("ok") is False:
                counts[f"{check} wrong"] += 1
        counts["any wrong"] += any(isinstance(verdict.get(c), dict) and verdict[c].get("ok") is False for c in CHECKS)
    return {kind: dict(counts) for kind, counts in summary.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbered", type=int, default=40)
    parser.add_argument("--generic", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retry", type=Path, help="an earlier verdicts file: re-audit only its unjudged rows")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open_read_only(database_path()) as con:
        rows = _rows(con, args.numbered, args.generic)
    kept: list[dict] = []
    if args.retry:
        earlier = [json.loads(line) for line in args.retry.read_text(encoding="utf-8").splitlines()]
        kept = [r for r in earlier if r["verdict"] is not None]
        redo = {r["sample"] for r in earlier if r["verdict"] is None}
        rows = [r for r in rows if r["sample"] in redo]
        if len(rows) != len(redo):
            raise ValueError("--retry needs the same --numbered and --generic counts as the earlier run")
    flawed = [r["sample"] for r in rows if r["numbered"] and numbers_in_text_flaw(r["code"])]
    if flawed:
        raise ValueError(f"passed numbered rows that break the answer form: {flawed}")
    results = list(run_jobs(audit_row, {r["sample"]: (r,) for r in rows}, args.workers))
    if len(results) != len(rows):
        raise RuntimeError(f"{len(rows) - len(results)} of {len(rows)} audit calls failed; see the log above")
    results = kept + results
    with args.out.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    logger.info("audited %d rows, $%.2f: %s", len(results), sum(r["cost_usd"] for r in results), summarize(results))


if __name__ == "__main__":
    main()
