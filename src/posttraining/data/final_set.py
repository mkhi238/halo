"""The final SFT set: per integer family, QUOTA verified train problems in MILP and in CP, one paradigm per problem,
plus every verified train problem of the continuous families; its train, val and test split; its overlap audit."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

import duckdb

from src.data.formulate.response_format import ANSWER_PATTERN, extract_code
from src.data.generate_problem_framework.problem_types import Spec
from src.data.generation.fill_quota import INTEGER_FAMILIES, QUOTA
from src.data.problem_frameworks.problem_store import split_for, stored_spec
from src.eval.benchmark_overlap import benchmark_index
from src.posttraining.data.export_sft import overlap_audit

LP_FAMILIES = ("product_mix", "blending", "bulk_shipping")
HOLDOUT_PERCENT = 5
REQUEST_MARKER = "\n\nRequested paradigm:"


@dataclass(frozen=True)
class Pick:
    problem_id: str
    paradigm: str
    candidate_id: str
    code: str
    family: str
    spec: Spec
    description: str


@dataclass(frozen=True)
class NumberedPick:
    problem_id: str
    paradigm: str
    candidate_id: str
    based_on: str | None
    code: str
    family: str
    spec: Spec
    description: str
    true_optimum: float
    data: dict


def stable_order(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


def final_split(problem_id: str) -> str:
    """val or test for HOLDOUT_PERCENT of train problems each, by a hash independent of split_for; else train."""
    bucket = int.from_bytes(stable_order(f"final:{problem_id}"), "big") % 100
    if bucket < HOLDOUT_PERCENT:
        return "val"
    return "test" if bucket < 2 * HOLDOUT_PERCENT else "train"


def _by_paradigms(verified: dict[str, set[str]]) -> tuple[list[str], list[str], list[str]]:
    """Problems verified only in MILP, only in CP, and in both, each in stable hash order."""
    milp_only = sorted((p for p, v in verified.items() if v == {"milp"}), key=stable_order)
    cp_only = sorted((p for p, v in verified.items() if v == {"cp"}), key=stable_order)
    both = sorted((p for p, v in verified.items() if v >= {"milp", "cp"}), key=stable_order)
    return milp_only, cp_only, both


def outside_parts(raw: dict, paradigm: str) -> tuple[str, str | None, str]:
    """An outside JSONL row's description, its code in `paradigm` (None when absent) and its markdown formulation."""
    if "prompt" in raw and len(raw["prompt"]) >= 3:
        request = raw["prompt"][1]["content"].partition(REQUEST_MARKER)[0]
        description = str(raw.get("description") or request).strip()
        assistant = raw["prompt"][2]["content"]
        match = ANSWER_PATTERN.search(assistant)
        markdown = assistant[: match.start()].strip() if match is not None else ""
        return description, extract_code(assistant, paradigm), markdown
    return str(raw.get("description", "")).strip(), raw.get("code"), str(raw.get("formulation_text", "")).strip()


def final_descriptions(
    con: duckdb.DuckDBPyConnection, numbered: bool = False
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Each generated problem's rewordings in variant order, then its numbered story when `numbered`; its final split."""
    query = (
        "SELECT p.problem_id, p.split, d.text FROM problem_frameworks.problems p"
        " JOIN problem_samples.{} d USING (problem_id) WHERE p.source = 'generated'"
    )
    found = con.execute(query.format("descriptions") + " ORDER BY d.variant").fetchall()
    if numbered:
        found += con.execute(query.format("numbered_descriptions")).fetchall()
    descriptions: dict[str, list[str]] = defaultdict(list)
    splits: dict[str, str] = {}
    for problem_id, recorded, text in found:
        descriptions[problem_id].append(text)
        split = recorded or split_for(problem_id)
        splits[problem_id] = final_split(problem_id) if split == "train" else split
    return descriptions, splits


def _audited_descriptions(
    con: duckdb.DuckDBPyConnection, numbered: bool
) -> tuple[dict[str, list[str]], set[str], dict]:
    """The final descriptions, the problems the overlap audit excludes, and the audit's counts."""
    benchmarks, benchmark_counts = benchmark_index(con)
    descriptions, splits = final_descriptions(con, numbered)
    overlap, blocked, cross_split = overlap_audit(benchmarks, descriptions, splits)
    audit = {
        "benchmark_rows": benchmark_counts,
        "excluded_benchmark_overlap_by_table": dict(overlap),
        "excluded_cross_split_overlap_problems": len(cross_split),
    }
    return descriptions, blocked | cross_split, audit


def choose(verified: dict[str, set[str]], quota: int) -> dict[str, str]:
    """Paradigm per chosen problem of one family: up to `quota` in MILP and in CP, each problem once; problems
    verified in both fill MILP's shortfall first, then CP's."""
    milp_only, cp_only, both = _by_paradigms(verified)
    milp = milp_only[:quota]
    to_milp = both[: quota - len(milp)]
    cp = cp_only[:quota]
    cp += both[len(to_milp) :][: quota - len(cp)]
    return dict.fromkeys(milp + to_milp, "milp") | dict.fromkeys(cp, "cp")


def choose_with_pairs(verified: dict[str, set[str]], quota: int, pair_target: int) -> dict[str, tuple[str, ...]]:
    """Up to `pair_target` paired MILP+CP problems plus `quota - paired` unique MILP and `quota - paired` unique CP."""
    if pair_target <= 0:
        return {p: (par,) for p, par in choose(verified, quota).items()}
    milp_only, cp_only, both = _by_paradigms(verified)
    paired = both[: min(pair_target, quota)]
    spare_both = both[len(paired) :]
    need_each = quota - len(paired)
    milp_unique = milp_only[:need_each]
    to_milp = spare_both[: need_each - len(milp_unique)]
    cp_unique = cp_only[:need_each]
    to_cp = spare_both[len(to_milp) :][: need_each - len(cp_unique)]
    chosen: dict[str, tuple[str, ...]] = {}
    for p in paired:
        chosen[p] = ("milp", "cp")
    for p in milp_unique + to_milp:
        chosen[p] = ("milp",)
    for p in cp_unique + to_cp:
        chosen[p] = ("cp",)
    return chosen


def final_picks(con: duckdb.DuckDBPyConnection) -> tuple[list[Pick], dict]:
    """The chosen verified formulations, overlapping problems left out, and what the audit excluded."""
    descriptions, excluded, audit = _audited_descriptions(con, numbered=False)
    found: dict[str, dict[str, dict[str, Pick]]] = defaultdict(lambda: defaultdict(dict))
    for problem_id, paradigm, candidate_id, code, family, objective, constraints in con.execute(
        """
        SELECT v.problem_id, v.paradigm, v.candidate_id, v.code, p.family, p.objective, p.constraints
        FROM problem_samples.verified_formulations v
        JOIN problem_frameworks.problems p USING (problem_id)
        WHERE p.source = 'generated' AND p.split = 'train' AND v.paradigm IN ('milp', 'cp')
        """
    ).fetchall():
        if problem_id in excluded or problem_id not in descriptions:
            continue
        spec = stored_spec(objective, constraints)
        found[family][problem_id][paradigm] = Pick(
            problem_id, paradigm, candidate_id, code, family, spec, descriptions[problem_id][0]
        )
    picks = []
    for family in INTEGER_FAMILIES:
        chosen = choose({p: set(by) for p, by in found[family].items()}, QUOTA)
        picks += [found[family][p][paradigm] for p, paradigm in chosen.items()]
    for family in LP_FAMILIES:
        picks += [by["milp"] for by in found[family].values() if "milp" in by]
    return sorted(picks, key=lambda p: stable_order(f"{p.problem_id}:{p.paradigm}")), audit


def numbered_picks(
    con: duckdb.DuckDBPyConnection, cp_cap: int | None = None, pair_target: int = 0
) -> tuple[list[NumberedPick], dict]:
    """Chosen native-prose numbered answers (rule-verified preferred, optional balanced pairs), overlap-audited."""
    _, excluded, audit = _audited_descriptions(con, numbered=True)
    found: dict[str, dict[str, dict[str, NumberedPick]]] = defaultdict(lambda: defaultdict(dict))
    for (
        problem_id,
        paradigm,
        candidate_id,
        based_on,
        code,
        family,
        objective,
        constraints,
        text,
        true_optimum,
        data,
    ) in con.execute(
        """
        SELECT d.problem_id, c.paradigm, c.candidate_id, c.based_on, c.code, p.family, p.objective,
               p.constraints, d.text, d.true_optimum, d.data::VARCHAR
        FROM problem_samples.numbered_descriptions d
        JOIN problem_samples.numbered_candidates c USING (problem_id)
        JOIN problem_frameworks.problems p USING (problem_id)
        WHERE p.source = 'generated' AND p.split = 'train'
          AND c.outcome = 'passed' AND c.paradigm IN ('milp', 'cp')
        QUALIFY row_number() OVER (
            PARTITION BY d.problem_id, c.paradigm
            ORDER BY (c.based_on IS NOT NULL) DESC, c.attempt, c.candidate_id
        ) = 1
        """
    ).fetchall():
        if problem_id in excluded:
            continue
        spec = stored_spec(objective, constraints)
        found[family][problem_id][paradigm] = NumberedPick(
            problem_id,
            paradigm,
            candidate_id,
            based_on,
            code,
            family,
            spec,
            text,
            float(true_optimum),
            json.loads(data),
        )

    milp_picks: list[NumberedPick] = []
    cp_picks: list[NumberedPick] = []
    paired_by_family: dict[str, int] = {}
    for family in INTEGER_FAMILIES:
        chosen = choose_with_pairs({p: set(by) for p, by in found[family].items()}, QUOTA, pair_target)
        paired_by_family[family] = sum(len(paradigms) == 2 for paradigms in chosen.values())
        for problem_id, paradigms in chosen.items():
            for paradigm in paradigms:
                (milp_picks if paradigm == "milp" else cp_picks).append(found[family][problem_id][paradigm])
    for family in LP_FAMILIES:
        milp_picks += [by["milp"] for by in found[family].values() if "milp" in by]
    if cp_cap is not None:
        cp_picks = sorted(cp_picks, key=lambda p: stable_order(f"{p.problem_id}:cp"))[:cp_cap]
    picks = sorted(milp_picks + cp_picks, key=lambda p: stable_order(f"{p.problem_id}:{p.paradigm}"))
    audit |= {
        "numbered_rule_verified": sum(p.based_on is not None for p in picks),
        "numbered_unaided": sum(p.based_on is None for p in picks),
        "paired_problems_by_family": paired_by_family,
        "paired_problems_total": sum(paired_by_family.values()),
    }
    return picks, audit
