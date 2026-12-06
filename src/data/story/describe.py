"""Problem descriptions: a structured brief per problem, written up by an LLM in a sampled setting and style."""

import argparse
import json
import logging
import re
from dataclasses import dataclass

import duckdb
import numpy as np

from src.data.generate_problem_framework.family_catalog import FAMILIES, SHARED_TEXT, FamilyInfo
from src.data.generate_problem_framework.problem_types import Spec
from src.data.llm.llm import chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.store import connect

logger = logging.getLogger(__name__)

PROVIDER = "mistral"
MODEL = "mistral-small-latest"
MAX_TOKENS = 900
TEMPERATURE = 0.9
STYLES = (
    "a narrative from the operations manager explaining the situation",
    "a concise technical specification",
    "a bullet-point list of requirements",
    "an email from a client asking for help",
    "a short case study",
    "a briefing written for a new analyst",
)
CHOICE_FORMULA = re.compile(r"i\s*(?://|%)\s*\w+")
SYSTEM_PROMPT = (
    "You write optimization problem statements for a dataset. You restate a given mathematical problem in a real-world "
    "setting without changing its meaning. You never solve it, never write a formulation and never write code."
)


@dataclass(frozen=True)
class Description:
    problem_id: str
    variant: int
    setting: str
    style: str
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


def problem_brief(family: FamilyInfo, spec: Spec, data_keys: list[str]) -> tuple[list[str], list[str]]:
    """The exact rules (objective first) and the data-field meanings a description must carry."""
    rules = [family.objective_text[spec.objective]]
    rules += [family.constraint_text[c] for c in spec.constraints if c in family.constraint_text]
    shared = [SHARED_TEXT[c] for c in spec.constraints if c in SHARED_TEXT]
    if shared:
        rules.append(f"Choice indices used by the next rules: {family.choice_text} (copy this definition exactly).")
        rules += shared
    fields = [family.field_text[k] for k in data_keys if k != "shared"]
    if "shared" in data_keys:
        fields.append(f"shared holds the parameters of the choice rules above; {family.choice_text}.")
    return rules, fields


def build_messages(setting: str, style: str, rules: list[str], fields: list[str]) -> list[dict[str, str]]:
    rule_lines = "\n".join(f"- {r}" for r in rules)
    field_lines = "\n".join(f"- {f}" for f in fields)
    user = (
        f"Write this problem as {style}, set in this scenario: {setting}.\n\n"
        f"Rules of the problem (state every one exactly; add none, drop none, keep min/max as given):\n{rule_lines}\n\n"
        f"Data fields (the numbers arrive later in a dictionary `data`):\n{field_lines}\n\n"
        "Requirements:\n"
        "- Explain each rule in the scenario's own terms, but keep its exact meaning.\n"
        "- Refer to every data field by its exact key, written in backticks like `cost[a][t]`, and say what it holds.\n"
        "- Every index stored in `shared` is a choice index as defined in the rules, never a plain item, task or "
        "product number; say so explicitly and give the choice-index definition with its formulas.\n"
        "- Do not invent any numbers or examples.\n"
        "- End with a section titled 'Data' listing each key and its meaning.\n"
        "- 150 to 400 words. Plain text, no code, no formulation, no solution."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def missing_keys(text: str, data_keys: list[str]) -> list[str]:
    """Data keys the description never names in backticks, as `key` or `key[...]`."""
    return [k for k in data_keys if not re.search(rf"`{re.escape(k)}[`\[]", text)]


def missing_formulas(text: str, choice_text: str, data_keys: list[str]) -> list[str]:
    """Choice-index formulas the description drops when it carries shared rules."""
    if "shared" not in data_keys:
        return []
    found = {re.sub(r"\s+", "", f) for f in CHOICE_FORMULA.findall(text)}
    return [f for f in CHOICE_FORMULA.findall(choice_text) if re.sub(r"\s+", "", f) not in found]


def describe_problem(
    rng: np.random.Generator, family: FamilyInfo, problem_id: str, spec: Spec, data_keys: list[str], variant: int
) -> Description | None:
    """One description of a problem, or None when it fails to name every data key."""
    setting = family.settings[int(rng.integers(0, len(family.settings)))]
    style = STYLES[int(rng.integers(0, len(STYLES)))]
    rules, fields = problem_brief(family, spec, data_keys)
    reply = chat(
        PROVIDER,
        MODEL,
        build_messages(setting, style, rules, fields),
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        purpose="describe",
    )
    missing = missing_keys(reply.text, data_keys) + missing_formulas(reply.text, family.choice_text, data_keys)
    if missing or "```" in reply.text:
        logger.warning("%s variant %d rejected: missing %s", problem_id, variant, missing)
        return None
    return Description(
        problem_id, variant, setting, style, reply.text.strip(), reply.tokens_in, reply.tokens_out, reply.cost_usd
    )


def _pending(con: duckdb.DuckDBPyConnection, variants: int, limit: int) -> list[tuple]:
    return con.execute(
        """
        SELECT p.problem_id, p.family, p.objective, p.constraints, any_value(i.data), list(DISTINCT d.variant)
        FROM problem_frameworks.problems p
        JOIN problem_frameworks.instances i USING (problem_id)
        LEFT JOIN problem_samples.descriptions d USING (problem_id)
        WHERE p.source = 'generated'
        GROUP BY ALL
        HAVING count(DISTINCT d.variant) < ?
        ORDER BY p.problem_id
        LIMIT ?
        """,
        [variants, limit],
    ).fetchall()


def _write(con: duckdb.DuckDBPyConnection, description: Description) -> None:
    con.execute(
        "INSERT INTO problem_samples.descriptions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            description.problem_id,
            description.variant,
            description.setting,
            description.style,
            f"{PROVIDER}/{MODEL}",
            description.text,
            description.tokens_in,
            description.tokens_out,
            description.cost_usd,
        ],
    )


def describe_pending(variants: int, limit: int, workers: int, seed: int) -> int:
    """Write descriptions until each pending problem has `variants` of them; returns how many were written."""
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        jobs = []
        for problem_id, family_name, objective, constraints, data, have in _pending(con, variants, limit):
            spec = Spec(objective, tuple(json.loads(constraints)))
            keys = sorted(json.loads(data))
            jobs += [(problem_id, FAMILIES[family_name], spec, keys, v) for v in range(variants) if v not in have]
        rngs = np.random.default_rng(seed).spawn(len(jobs))
        labelled = {
            f"{pid} variant {v}": (rng, f, pid, spec, keys, v)
            for rng, (pid, f, spec, keys, v) in zip(rngs, jobs, strict=True)
        }
        written = 0
        for description in run_jobs(describe_problem, labelled, workers):
            if description is not None:
                _write(con, description)
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    written = describe_pending(args.variants, args.limit, args.workers, args.seed)
    logger.info("descriptions written: %d", written)


if __name__ == "__main__":
    main()
