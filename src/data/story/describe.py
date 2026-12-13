"""Problem descriptions: a structured brief per problem, written up by an LLM in a sampled setting and style.

With --numbers-in-text it writes one story per train problem that states one instance's numbers in the text.
"""

import argparse
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

import duckdb
import numpy as np

from src.data.generate_numbers.generate_numbers import binding_rules
from src.data.generate_problem_framework.family_catalog import FAMILIES, SHARED_TEXT, FamilyInfo
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.data.llm.llm import OPENROUTER_TEACHER, Reply, chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.store import connect

logger = logging.getLogger(__name__)

PROVIDER = "openrouter"
MODEL = OPENROUTER_TEACHER
MAX_TOKENS = 900
NUMBERS_MAX_TOKENS = 3000
TEMPERATURE = 0.9
STORY_ATTEMPTS = 3
STYLES = (
    "a narrative from the operations manager explaining the situation",
    "a concise technical specification",
    "a bullet-point list of requirements",
    "an email from a client asking for help",
    "a short case study",
    "a briefing written for a new analyst",
)
CHOICE_FORMULA = re.compile(r"i\s*(?://|%)\s*\w+")
NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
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
    fields = [family.field_meaning(spec.objective, k) for k in data_keys if k != "shared"]
    if "shared" in data_keys:
        fields.append(f"shared holds the parameters of the choice rules above; {family.choice_text}.")
    return rules, fields


def build_messages(
    setting: str, style: str, rules: list[str], fields: list[str], has_shared: bool
) -> list[dict[str, str]]:
    """The story request; the choice-index requirement appears only for a problem whose data has `shared`."""
    rule_lines = "\n".join(f"- {r}" for r in rules)
    field_lines = "\n".join(f"- {f}" for f in fields)
    shared_requirement = (
        "- Every index stored in `shared` is a choice index as defined in the rules, never a plain item, task or "
        "product number; say so explicitly and give the choice-index definition with its formulas.\n"
        if has_shared
        else ""
    )
    user = (
        f"Write this problem as {style}, set in this scenario: {setting}.\n\n"
        f"Rules of the problem (state every one exactly; add none, drop none, keep min/max as given):\n{rule_lines}\n\n"
        f"Data fields (the numbers arrive later in a dictionary `data`):\n{field_lines}\n\n"
        "Requirements:\n"
        "- Explain each rule in the scenario's own terms, but keep its exact meaning.\n"
        "- Refer to every data field by its exact key, written in backticks like `cost[a][t]`, and say what it holds.\n"
        f"{shared_requirement}"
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


def accepted_reply(
    label: str,
    messages: list[dict],
    max_tokens: int,
    flaws: Callable[[str], dict],
    temperature: float = TEMPERATURE,
    purpose: str = "describe",
) -> Reply | None:
    """The first of up to STORY_ATTEMPTS replies with no flaw, its tokens and cost summed over every attempt; or None."""
    tokens_in = tokens_out = 0
    cost_usd = 0.0
    for attempt in range(1, STORY_ATTEMPTS + 1):
        reply = chat(PROVIDER, MODEL, messages, max_tokens=max_tokens, temperature=temperature, purpose=purpose)
        tokens_in += reply.tokens_in
        tokens_out += reply.tokens_out
        cost_usd += reply.cost_usd
        found = {name: flaw for name, flaw in flaws(reply.text).items() if flaw}
        if not found:
            return Reply(reply.text, tokens_in, tokens_out, cost_usd, reply.finish_reason)
        logger.warning("%s attempt %d/%d rejected: %s", label, attempt, STORY_ATTEMPTS, found)
    return None


def describe_problem(
    rng: np.random.Generator, family: FamilyInfo, problem_id: str, spec: Spec, data_keys: list[str], variant: int
) -> Description | None:
    """One description of a problem, or None when every attempt fails to name every data key."""
    setting = family.settings[int(rng.integers(0, len(family.settings)))]
    style = STYLES[int(rng.integers(0, len(STYLES)))]
    rules, fields = problem_brief(family, spec, data_keys)
    reply = accepted_reply(
        f"{problem_id} variant {variant}",
        build_messages(setting, style, rules, fields, "shared" in data_keys),
        MAX_TOKENS,
        lambda text: {
            "missing": missing_keys(text, data_keys) + missing_formulas(text, family.choice_text, data_keys),
            "code fence": "```" in text,
        },
    )
    if reply is None:
        return None
    return Description(
        problem_id, variant, setting, style, reply.text.strip(), reply.tokens_in, reply.tokens_out, reply.cost_usd
    )


def choice_rules(family: FamilyInfo, spec: Spec, data: dict) -> list[str]:
    """The instance's choice constraints as plain sentences, each choice index decoded into its decision."""

    def decision(index: int) -> str:
        quotient, remainder = divmod(index, data[family.choice_divisor]) if family.choice_divisor else (None, None)
        return family.choice_phrase.format(index=index, quotient=quotient, remainder=remainder)

    rules = []
    for kind, value in data.get("shared", {}).items():
        if kind not in spec.constraints:
            continue
        if kind == "implies":
            rules += [f"If the plan includes {decision(i)}, it must also include {decision(j)}." for i, j in value]
        elif kind == "excludes":
            rules += [f"The plan may not include both {decision(i)} and {decision(j)}." for i, j in value]
        elif kind == "either_or":
            rules += [f"The plan must include {decision(i)} or {decision(j)}, or both." for i, j in value]
        elif kind in ("at_most_k", "at_least_k"):
            bound = "At most" if kind == "at_most_k" else "At least"
            listed = "; ".join(decision(i) for i in value["group"])
            rules.append(f"{bound} {value['k']} of these may happen: {listed}.")
        elif kind == "budget":
            listed = "; ".join(f"{decision(i)} uses {w}" for i, w in enumerate(value["weight"]))
            rules.append(
                f"Each of these decisions uses some units of a shared budget of {value['limit']}, and the decisions "
                f"taken may use at most that in total: {listed}."
            )
        else:
            raise ValueError(f"unknown shared constraint {kind!r}")
    return rules


def numbers_brief(family: FamilyInfo, spec: Spec, data: dict) -> tuple[list[str], list[str], dict]:
    """The rules, field meanings and numbers a numbers-in-text story is written from: choice rules decoded."""
    plain = {k: v for k, v in data.items() if k != "shared"}
    rules, fields = problem_brief(
        family, Spec(spec.objective, tuple(c for c in spec.constraints if c not in SHARED_TEXT)), sorted(plain)
    )
    return rules + choice_rules(family, spec, data), fields, plain


def _numbers(value: object) -> list[float]:
    if isinstance(value, dict):
        return [n for item in value.values() for n in _numbers(item)]
    if isinstance(value, list):
        return [n for item in value for n in _numbers(item)]
    return [] if isinstance(value, bool) or value is None else [abs(float(value))]


def _stated(sentences: list[str]) -> list[float]:
    return [float(match) for sentence in sentences for match in NUMBER.findall(sentence)]


def missing_numbers(text: str, data: dict) -> list[float]:
    """Numbers of the instance that the text never states (thousands separators allowed)."""
    stated = {float(match.replace(",", "")) for match in NUMBER.findall(text)}
    return sorted({n for n in _numbers(data) if n not in stated})


def build_numbers_messages(setting: str, style: str, rules: list[str], fields: list[str], data: dict) -> list[dict]:
    rule_lines = "\n".join(f"- {r}" for r in rules)
    field_lines = "\n".join(f"- {f}" for f in fields)
    user = (
        f"Write this problem as {style}, set in this scenario: {setting}.\n\n"
        f"Rules of the problem (state every one exactly; add none, drop none, keep min/max as given):\n{rule_lines}\n\n"
        f"What each data key means:\n{field_lines}\n\n"
        f"The numbers of this problem:\n{json.dumps(data)}\n\n"
        "Requirements:\n"
        "- State every number above in the text, written exactly as given (40 stays 40, 0.35 stays 0.35); use a "
        "markdown table for any grid of numbers.\n"
        "- Name the items by their numbers as the data counts them, starting from 0 (worker 0, worker 1, ...).\n"
        "- Never write a data key, a variable name or backticks; say what each number means in the scenario's terms.\n"
        "- Explain each rule in the scenario's own terms, but keep its exact meaning.\n"
        "- Plain text and tables only: no code, no formulation, no solution."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


@dataclass(frozen=True)
class NumberedDescription:
    problem_id: str
    instance: Instance
    setting: str
    style: str
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


def named_keys(text: str, data_keys: list[str]) -> list[str]:
    """Data keys the text writes out as code would: indexed like `cost[`, or a snake_case key as a word."""
    return [
        k for k in data_keys if re.search(rf"\b{re.escape(k)}\[", text) or ("_" in k and re.search(rf"\b{k}\b", text))
    ]


def pick_instance(family: FamilyInfo, spec: Spec, instances: list[Instance]) -> Instance | None:
    """The optimal instance on which the most constraints change the optimum when dropped, the smallest on a tie."""
    optimal = [i for i in instances if i.result.status == OPTIMAL]
    return max(optimal, key=lambda i: (binding_rules(family, spec, i), -len(json.dumps(i.data))), default=None)


def describe_with_numbers(
    rng: np.random.Generator, family: FamilyInfo, problem_id: str, spec: Spec, instances: list[Instance]
) -> NumberedDescription | None:
    """One story stating every number of the instance that checks the most rules, or None when the story drops a
    number or writes a data key."""
    instance = pick_instance(family, spec, instances)
    if instance is None:
        logger.warning("%s: no optimal instance; skipped", problem_id)
        return None
    setting = family.settings[int(rng.integers(0, len(family.settings)))]
    style = STYLES[int(rng.integers(0, len(STYLES)))]
    rules, fields, plain = numbers_brief(family, spec, instance.data)
    stated_rules = _stated(choice_rules(family, spec, instance.data))
    reply = accepted_reply(
        problem_id,
        build_numbers_messages(setting, style, rules, fields, plain),
        NUMBERS_MAX_TOKENS,
        lambda text: {
            "missing numbers": missing_numbers(text, {"data": plain, "rules": stated_rules})[:10],
            "data keys written out": named_keys(text, sorted(plain)),
            "backticks": "`" in text,
        },
    )
    if reply is None:
        return None
    return NumberedDescription(
        problem_id, instance, setting, style, reply.text.strip(), reply.tokens_in, reply.tokens_out, reply.cost_usd
    )


def _pending_numbered(
    con: duckdb.DuckDBPyConnection, limit: int, families: list[str] | None, verified_only: bool = False
) -> list[tuple]:
    verified_clause = (
        " AND EXISTS (SELECT 1 FROM problem_samples.verified_formulations v"
        " WHERE v.problem_id = p.problem_id AND v.paradigm IN ('milp', 'cp'))"
        if verified_only
        else ""
    )
    return con.execute(
        f"""
        SELECT p.problem_id, p.family, p.objective, p.constraints,
               list((i.data, i.status, i.true_optimum) ORDER BY i.instance_id)
        FROM problem_frameworks.problems p
        JOIN problem_frameworks.instances i USING (problem_id)
        WHERE p.source = 'generated' AND p.split = 'train' AND list_contains(?, p.family)
          AND p.problem_id NOT IN (SELECT problem_id FROM problem_samples.numbered_descriptions)
          {verified_clause}
        GROUP BY p.problem_id, p.family, p.objective, p.constraints
        ORDER BY row_number() OVER (PARTITION BY p.family ORDER BY hash(p.problem_id)), p.family
        LIMIT ?
        """,
        [families or list(FAMILIES), limit],
    ).fetchall()


def describe_numbered_pending(
    limit: int, workers: int, seed: int, families: list[str] | None = None, verified_only: bool = False
) -> int:
    """Write a numbers-in-text story for up to `limit` train problems that lack one; returns how many were written."""
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        pending = _pending_numbered(con, limit, families, verified_only=verified_only)
        rngs = np.random.default_rng(seed).spawn(len(pending))
        labelled = {
            problem_id: (
                rng,
                FAMILIES[family_name],
                problem_id,
                Spec(objective, tuple(json.loads(constraints))),
                [Instance(json.loads(d), Result(status, optimum, None)) for d, status, optimum in rows],
            )
            for rng, (problem_id, family_name, objective, constraints, rows) in zip(rngs, pending, strict=True)
        }
        written = 0
        for story in run_jobs(describe_with_numbers, labelled, workers):
            if story is not None:
                con.execute(
                    "INSERT INTO problem_samples.numbered_descriptions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        story.problem_id,
                        json.dumps(story.instance.data),
                        story.instance.result.objective,
                        story.setting,
                        story.style,
                        f"{PROVIDER}/{MODEL}",
                        story.text,
                        story.tokens_in,
                        story.tokens_out,
                        story.cost_usd,
                    ],
                )
                written += 1
    return written


def _pending(
    con: duckdb.DuckDBPyConnection, variants: int, limit: int, families: list[str] | None = None
) -> list[tuple]:
    return con.execute(
        """
        SELECT p.problem_id, p.family, p.objective, p.constraints, any_value(i.data), list(DISTINCT d.variant)
        FROM problem_frameworks.problems p
        JOIN problem_frameworks.instances i USING (problem_id)
        LEFT JOIN problem_samples.descriptions d USING (problem_id)
        WHERE p.source = 'generated' AND list_contains(?, p.family)
        GROUP BY ALL
        HAVING count(DISTINCT d.variant) < ?
        ORDER BY p.problem_id
        LIMIT ?
        """,
        [families or list(FAMILIES), variants, limit],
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


def describe_pending(variants: int, limit: int, workers: int, seed: int, families: list[str] | None = None) -> int:
    """Write descriptions until each pending problem has `variants` of them; returns how many were written."""
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        jobs = []
        for problem_id, family_name, objective, constraints, data, have in _pending(con, variants, limit, families):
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
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES), help="repeatable; default all")
    parser.add_argument("--numbers-in-text", action="store_true", help="one story per train problem with its numbers")
    parser.add_argument(
        "--verified-only", action="store_true", help="with --numbers-in-text, describe only verified train problems"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.numbers_in_text:
        written = describe_numbered_pending(args.limit, args.workers, args.seed, args.family, args.verified_only)
    else:
        written = describe_pending(args.variants, args.limit, args.workers, args.seed, args.family)
    logger.info("descriptions written: %d", written)


if __name__ == "__main__":
    main()
