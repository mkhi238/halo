"""Candidate formulations: an LLM writes `solve(data)` in a requested paradigm from a description; the sandbox scores it.

With --verify it makes, per problem with a numbered story, a formulation that reads `data` and passes the stored and the
rule-testing instances (an earlier passed answer that still passes, or a new one). With --numbers-in-text it answers the
numbered stories, as the public benchmarks are asked, by rewriting that verified formulation with the numbers typed in.
"""

import argparse
import json
import logging
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import duckdb
import yaml

from src.data.formulate.response_format import LIBRARY_RULES as LIBRARY_RULES
from src.data.formulate.response_format import (
    QUESTION_ARGUMENT,
    milp_code_flaw,
    numbers_in_text_flaw,
    numbers_in_text_request,
    unround,
)
from src.data.formulate.response_format import SYSTEM_PROMPT as SYSTEM_PROMPT
from src.data.formulate.response_format import extract_code as extract_code
from src.data.formulate.score_candidate import (
    FAILED,
    PASSED,
    SOLUTION_CHECK_FAILED,
    Verdict,
    run_candidate,
    score_candidate,
)
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.data.llm.llm import BudgetExceeded, ProviderError, chat
from src.data.llm.llm_job_pool import run_jobs
from src.data.paradigms import PARADIGMS, Paradigm
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, get_grading_instances, get_instances
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.data.store import connect

logger = logging.getLogger(__name__)

PROVIDER = "nebius"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MAX_TOKENS = 2500
NUMBERS_MAX_TOKENS = 4000
TEMPERATURE = 0.2
REWRITE_REQUEST = (
    "\n\nThis formulation of the problem reads its numbers from a dict and passes every check:\n```python\n{code}\n```\n"
    "For this statement that dict is {data}.\nWrite your answer as this same model with the statement's numbers typed in "
    "where the model uses them, opened by the docstring analysis. Do not build a dict of the numbers."
)
TRANSLATE_REQUEST = (
    "\n\nThis {source_paradigm} formulation of this exact problem passes every check:\n```python\n{code}\n```\n"
    "Write an equivalent {target_paradigm} formulation with the statement's numbers typed directly into the model, "
    "opened by the docstring analysis. Do not build a dict of the numbers and do not use {source_paradigm} libraries."
)
FEWSHOT_DIR = Path(__file__).with_name("fewshot")
HINT_MODES = ("off", "on", "split")
HINTS_PATH = Path(__file__).parents[1] / "generate_problem_framework" / "family_hints.json"
NUMBERS_IN_TEXT_RULES = (
    " When the statement states its own numbers, open solve with a docstring that analyses the problem: what each "
    "decision variable means and where it sits in the vector, the objective, and every rule written as a linear "
    "expression with the statement's numbers. Then build the model with those numbers typed in. Never read the "
    "`data` argument and never parse the statement text. Before writing the code, check the errors teachers "
    "most often make: a grid of R rows and C columns flattens as C * r + c, never R * r + c; a quantity switched by "
    "a binary needs both bounds, at least the minimum times the binary and at most a true upper limit times the "
    "binary, so nothing is produced or shipped while the binary is 0; two tasks that must not overlap, or a task "
    "and a blocked window, need one binary choosing which comes first, with a big-M of at least the horizon; and "
    "the objective uses exactly the quantity the statement names, nothing added or scaled."
)


@dataclass(frozen=True)
class Teacher:
    provider: str
    model: str

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"


DEFAULT_TEACHER = Teacher(PROVIDER, MODEL)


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
    model: str


def build_request(paradigm: Paradigm, description: str, solution_text: str) -> str:
    return (
        f"{description}\n\nRequested paradigm: {paradigm.upper()}. {LIBRARY_RULES[paradigm]}\n"
        f"The function receives the data as a dict with exactly the keys named above; {solution_text}."
    )


@cache
def _hints() -> dict[str, dict[str, str]]:
    return json.loads(HINTS_PATH.read_text(encoding="utf-8"))


def teacher_hint(family: str, paradigm: Paradigm) -> str:
    """The family's modelling concept and its form in the paradigm, for the teacher's prompt only."""
    hint = _hints()[family]
    return f"\n\nModelling notes for this kind of problem: {hint['concept']} In {paradigm.upper()}: {hint[paradigm]}"


@cache
def fewshot_messages(paradigm: Paradigm, numbers_in_text: bool = False) -> list[dict[str, str]]:
    """The paradigm's hand-written examples as alternating user/assistant turns."""
    name = f"{paradigm}_numbers" if numbers_in_text else paradigm
    examples = yaml.safe_load((FEWSHOT_DIR / f"{name}.yaml").read_text())
    messages = []
    for example in examples:
        description = example["description"].strip()
        request = (
            numbers_in_text_request(paradigm, description)
            if numbers_in_text
            else build_request(paradigm, description, example["solution_format"])
        )
        messages.append({"role": "user", "content": request})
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
    teacher: Teacher = DEFAULT_TEACHER,
    first_attempt: int = 0,
    hints: bool = False,
) -> list[Candidate]:
    """One attempt plus one repair attempt when the first fails; every attempt is returned for the record."""
    family = FAMILIES[family_name]
    request = build_request(paradigm, description, family.solution_text)
    if hints:
        request += teacher_hint(family_name, paradigm)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *fewshot_messages(paradigm)]
    messages.append({"role": "user", "content": request})
    return _attempts(
        paradigm,
        problem_id,
        variant,
        messages,
        lambda code: score_candidate(family_name, spec, instances, code),
        MAX_TOKENS,
        teacher,
        first_attempt,
    )


def formulate_with_numbers(
    paradigm: Paradigm,
    problem_id: str,
    description: str,
    spec: Spec,
    family_name: str,
    result: Result,
    verified: tuple[str, dict],
    teacher: Teacher = DEFAULT_TEACHER,
    first_attempt: int = 0,
) -> list[Candidate]:
    """Rewrite a verified formulation (its code and this story's data) for a story that states its numbers; graded on
    status and objective with solve given only the text."""
    code, data = verified
    request = numbers_in_text_request(paradigm, description) + REWRITE_REQUEST.format(code=code, data=json.dumps(data))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + NUMBERS_IN_TEXT_RULES},
        *fewshot_messages(paradigm, numbers_in_text=True),
        {"role": "user", "content": request},
    ]
    asked = (Instance({QUESTION_ARGUMENT: description}, result),)

    def score(code: str) -> Verdict:
        flaw = numbers_in_text_flaw(code)
        if flaw is not None:
            return Verdict(FAILED, flaw)
        return score_candidate(family_name, spec, asked, code, check_solution=False)

    return _attempts(paradigm, problem_id, 0, messages, score, NUMBERS_MAX_TOKENS, teacher, first_attempt)


def _attempts(
    paradigm: Paradigm,
    problem_id: str,
    variant: int,
    messages: list[dict],
    score: Callable[[str], Verdict],
    max_tokens: int,
    teacher: Teacher,
    first_attempt: int,
) -> list[Candidate]:
    candidates = []
    for attempt in range(first_attempt, first_attempt + 2):
        try:
            reply = chat(
                teacher.provider,
                teacher.model,
                messages,
                max_tokens=max_tokens,
                temperature=TEMPERATURE,
                purpose="formulate",
            )
        except (ProviderError, BudgetExceeded):
            if not candidates:
                raise
            logger.exception("%s v%d: repair attempt not made", problem_id, variant)
            break
        code = extract_code(reply.text, paradigm)
        if code is None:
            outcome, reason, code = FAILED, "answer not in the required format", reply.text
            feedback = reason
        else:
            verdict = score(code)
            outcome, reason, feedback = verdict.outcome, verdict.reason, verdict.feedback or verdict.reason
        candidates.append(
            Candidate(
                problem_id,
                variant,
                attempt,
                code,
                outcome,
                reason,
                reply.tokens_in,
                reply.tokens_out,
                reply.cost_usd,
                teacher.name,
            )
        )
        if outcome != FAILED:
            break
        messages += [
            {"role": "assistant", "content": reply.text},
            {
                "role": "user",
                "content": (
                    f"Running your model failed: {feedback}\nCheck each rule of the statement against your "
                    "constraints and the variable layout against the data. Fix the model and answer in the same format."
                ),
            },
        ]
    return candidates


def _pending(
    con: duckdb.DuckDBPyConnection,
    paradigm: Paradigm,
    limit: int,
    families: list[str] | None = None,
    problem_ids: list[str] | None = None,
) -> list[tuple]:
    """Described variants of the families without a candidate in the paradigm; given problem_ids, only those
    problems and only each one's first variant."""
    wanted = [name for name, info in FAMILIES.items() if paradigm in info.paradigms and name in (families or FAMILIES)]
    return con.execute(
        """
        SELECT d.problem_id, d.variant, d.text, p.family, p.objective, p.constraints
        FROM problem_samples.descriptions d
        JOIN problem_frameworks.problems p USING (problem_id)
        WHERE p.source = 'generated' AND list_contains(?, p.family) AND NOT EXISTS (
            SELECT 1 FROM problem_samples.candidates c WHERE c.problem_id = d.problem_id AND c.variant = d.variant AND c.paradigm = ?
        ) AND (? IS NULL OR (list_contains(?, d.problem_id) AND d.variant = (
            SELECT min(e.variant) FROM problem_samples.descriptions e WHERE e.problem_id = d.problem_id
        )))
        ORDER BY d.problem_id, d.variant
        LIMIT ?
        """,
        [wanted, paradigm, problem_ids, problem_ids, limit],
    ).fetchall()


def _write(con: duckdb.DuckDBPyConnection, paradigm: Paradigm, candidate: Candidate) -> None:
    con.execute(
        "INSERT INTO problem_samples.candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            _candidate_id(paradigm, candidate.problem_id, candidate.variant, candidate.attempt),
            candidate.problem_id,
            candidate.variant,
            paradigm,
            candidate.attempt,
            candidate.model,
            candidate.code,
            candidate.outcome,
            candidate.reason,
            candidate.tokens_in,
            candidate.tokens_out,
            candidate.cost_usd,
        ],
    )


def _require_solver(paradigm: Paradigm) -> None:
    module = {"milp": "scipy.optimize", "cp": "ortools.sat.python.cp_model", "maxsat": "pysat.examples.rc2"}
    probe = run_candidate(f"import {module[paradigm]}\ndef solve(data): return True", [{}])
    if probe.error or probe.results != [{"ok": True}]:
        raise RuntimeError(
            f"Cannot start the {paradigm} solver in the candidate sandbox: {probe.error or probe.results}"
        )


def formulate_pending(
    paradigm: Paradigm,
    limit: int,
    workers: int,
    families: list[str] | None = None,
    teacher: Teacher = DEFAULT_TEACHER,
    problem_ids: list[str] | None = None,
    hints: bool = False,
) -> dict[str, int]:
    """Formulate each described variant of the families (all by default) without a candidate, or only the first
    variant of the given problems, with the family hint in the teacher's request when `hints`; counts per outcome."""
    counts: dict[str, int] = {}
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        pending = _pending(con, paradigm, limit, families, problem_ids)
        if not pending:
            return counts
        _require_solver(paradigm)
        instances_by_problem = {pid: get_instances(con, pid) for pid in dict.fromkeys(row[0] for row in pending)}
        jobs = [
            (
                pid,
                variant,
                text,
                Spec(objective, tuple(json.loads(constraints))),
                family,
                instances_by_problem[pid],
                teacher,
                0,
                hints,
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


def verify_problem(
    paradigm: Paradigm,
    problem_id: str,
    family_name: str,
    spec: Spec,
    instances: tuple[Instance, ...],
    earlier: list[tuple[str, str]],
    description: tuple[int, str, int],
    teacher: Teacher | None,
    hints: bool = False,
) -> tuple[str, list[Candidate], tuple[str, str] | None]:
    """The first earlier passed candidate (id, code) that passes `instances`, else a new teacher answer to the
    description (variant, text, first attempt number); returns the problem, its new attempts and the verified (id,
    code) or None; with no teacher only the earlier candidates are tried."""
    for candidate_id, code in earlier:
        if score_candidate(family_name, spec, instances, code).outcome == PASSED:
            return problem_id, [], (candidate_id, code)
    if teacher is None:
        return problem_id, [], None
    variant, text, first_attempt = description
    candidates = formulate(
        paradigm, problem_id, variant, text, spec, family_name, instances, teacher, first_attempt, hints
    )
    final = candidates[-1]
    if final.outcome != PASSED:
        return problem_id, candidates, None
    return problem_id, candidates, (_candidate_id(paradigm, problem_id, variant, final.attempt), final.code)


def _candidate_id(paradigm: Paradigm, problem_id: str, variant: int, attempt: int) -> str:
    return f"{paradigm}/{problem_id}-v{variant}-a{attempt}"


def _pending_verification(
    con: duckdb.DuckDBPyConnection,
    paradigm: Paradigm,
    limit: int,
    problem_ids: list[str] | None = None,
    families: list[str] | None = None,
) -> list[tuple]:
    """Problems (all, or only `problem_ids` and `families`) with rule instances drawn and no verified formulation: id, family,
    objective, constraints, and the first generic description's variant, text and next free attempt number."""
    return con.execute(
        """
        SELECT p.problem_id, p.family, p.objective, p.constraints, d.variant, d.text,
               coalesce((SELECT max(c.attempt) + 1 FROM problem_samples.candidates c
                         WHERE c.problem_id = d.problem_id AND c.variant = d.variant AND c.paradigm = ?), 0)
        FROM problem_frameworks.problems p
        JOIN problem_frameworks.rule_coverage USING (problem_id)
        JOIN problem_samples.descriptions d USING (problem_id)
        WHERE NOT EXISTS (SELECT 1 FROM problem_samples.verified_formulations v
                          WHERE v.problem_id = p.problem_id AND v.paradigm = ?)
          AND (?::VARCHAR[] IS NULL OR list_contains(?::VARCHAR[], p.problem_id))
          AND (?::VARCHAR[] IS NULL OR list_contains(?::VARCHAR[], p.family))
        QUALIFY row_number() OVER (PARTITION BY p.problem_id ORDER BY d.variant) = 1
        ORDER BY hash(p.problem_id)
        LIMIT ?
        """,
        [paradigm, paradigm, problem_ids, problem_ids, families, families, limit],
    ).fetchall()


def gets_hint(problem_id: str, hints: str) -> bool:
    """Whether the problem's request carries its family hint: always, never, or for half the problems by a stable
    hash, so one run compares the two."""
    return hints == "on" or (hints == "split" and zlib.crc32(problem_id.encode()) % 2 == 0)


def _earlier_answers(
    con: duckdb.DuckDBPyConnection, paradigm: Paradigm, problem_id: str, regrade_failed: bool
) -> list[tuple[str, str]]:
    """(id, code) of the problem's passed answers, then, with regrade_failed, those that failed only the solution check."""
    return con.execute(
        "SELECT candidate_id, code FROM problem_samples.candidates"
        " WHERE problem_id = ? AND paradigm = ? AND (outcome = ? OR (? AND failure_reason LIKE ?))"
        " ORDER BY outcome = ? DESC, variant, attempt",
        [problem_id, paradigm, PASSED, regrade_failed, f"%{SOLUTION_CHECK_FAILED}%", PASSED],
    ).fetchall()


def verify_pending(
    paradigm: Paradigm,
    limit: int,
    workers: int,
    teacher: Teacher | None,
    hints: str = "off",
    problem_ids: list[str] | None = None,
    families: list[str] | None = None,
) -> dict[str, int]:
    """Make a verified formulation for each pending problem (all, or only `problem_ids` and `families`); counts of reused, new and
    missing ones. With no teacher, answers that failed only the solution check are re-graded too."""
    counts = {"reused": 0, "new": 0, "none": 0}
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        _require_solver(paradigm)
        jobs = {}
        for pid, family, objective, constraints, variant, text, next_attempt in _pending_verification(
            con, paradigm, limit, problem_ids, families
        ):
            earlier = _earlier_answers(con, paradigm, pid, regrade_failed=teacher is None)
            spec = Spec(objective, tuple(json.loads(constraints)))
            instances = get_grading_instances(con, pid)
            jobs[pid] = (
                paradigm,
                pid,
                family,
                spec,
                instances,
                earlier,
                (variant, text, next_attempt),
                teacher,
                gets_hint(pid, hints),
            )
        for problem_id, candidates, verified in run_jobs(verify_problem, jobs, workers):
            con.begin()
            try:
                for candidate in candidates:
                    _write(con, paradigm, candidate)
                if verified is None or candidates:
                    con.executemany(
                        "INSERT OR REPLACE INTO problem_samples.failed_verifications VALUES (?, ?, ?, ?)",
                        [(cid, problem_id, paradigm, len(jobs[problem_id][4])) for cid, _ in jobs[problem_id][5]],
                    )
                if verified is not None:
                    con.execute(
                        "INSERT INTO problem_samples.verified_formulations VALUES (?, ?, ?, ?, ?)",
                        [problem_id, paradigm, verified[0], verified[1], len(jobs[problem_id][4])],
                    )
                con.commit()
            except Exception:
                con.rollback()
                raise
            kind = "none" if verified is None else "new" if candidates else "reused"
            counts[kind] += 1
            logger.info("%s: %s", problem_id, kind)
    return counts


def _pending_numbered(
    con: duckdb.DuckDBPyConnection, paradigm: Paradigm, limit: int, families: list[str] | None
) -> list[tuple]:
    """Numbered stories with a verified formulation and no answer rewritten from it yet, with the next attempt."""
    return con.execute(
        """
        SELECT d.problem_id, d.text, p.family, p.objective, p.constraints, d.true_optimum, d.data::VARCHAR,
               v.candidate_id, v.code,
               coalesce((SELECT max(c.attempt) + 1 FROM problem_samples.numbered_candidates c
                         WHERE c.problem_id = d.problem_id AND c.paradigm = ?), 0)
        FROM problem_samples.numbered_descriptions d
        JOIN problem_frameworks.problems p USING (problem_id)
        JOIN problem_samples.verified_formulations v ON v.problem_id = d.problem_id AND v.paradigm = ?
        WHERE list_contains(?, p.family) AND NOT EXISTS (
            SELECT 1 FROM problem_samples.numbered_candidates c
            WHERE c.problem_id = d.problem_id AND c.paradigm = ? AND c.based_on IS NOT NULL
        )
        ORDER BY row_number() OVER (PARTITION BY p.family ORDER BY hash(d.problem_id)), p.family
        LIMIT ?
        """,
        [paradigm, paradigm, families or list(FAMILIES), paradigm, limit],
    ).fetchall()


def formulate_numbered_pending(
    paradigm: Paradigm, limit: int, workers: int, families: list[str] | None, teacher: Teacher
) -> dict[str, int]:
    """Rewrite each pending numbered story's verified formulation with its numbers; counts per final outcome."""
    counts: dict[str, int] = {}
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        _require_solver(paradigm)
        pending = _pending_numbered(con, paradigm, limit, families)
        based_on = {row[0]: row[7] for row in pending}
        labelled = {
            pid: (
                paradigm,
                pid,
                text,
                Spec(objective, tuple(json.loads(constraints))),
                family,
                Result(OPTIMAL, opt, None),
                (code, json.loads(data)),
                teacher,
                next_attempt,
            )
            for pid, text, family, objective, constraints, opt, data, _, code, next_attempt in pending
        }
        for candidates in run_jobs(formulate_with_numbers, labelled, workers):
            con.executemany(
                "INSERT INTO problem_samples.numbered_candidates (candidate_id, problem_id, paradigm, attempt, model,"
                " code, outcome, failure_reason, tokens_in, tokens_out, cost_usd, based_on)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    [
                        f"{paradigm}/{c.problem_id}-numbers-a{c.attempt}",
                        c.problem_id,
                        paradigm,
                        c.attempt,
                        c.model,
                        c.code,
                        c.outcome,
                        c.reason,
                        c.tokens_in,
                        c.tokens_out,
                        c.cost_usd,
                        based_on[c.problem_id],
                    ]
                    for c in candidates
                ],
            )
            final = candidates[-1]
            counts[final.outcome] = counts.get(final.outcome, 0) + 1
            logger.info("%s: %s %s", final.problem_id, final.outcome, (final.reason or "")[:200])
    return counts


def formulate_pair_counterpart(
    target_paradigm: Paradigm,
    source_paradigm: Paradigm,
    problem_id: str,
    description: str,
    spec: Spec,
    family_name: str,
    result: Result,
    source_code: str,
    teacher: Teacher = DEFAULT_TEACHER,
    first_attempt: int = 0,
) -> list[Candidate]:
    """Translate a passing numbered formulation into the opposite paradigm and verify on the problem's optimum."""
    request = numbers_in_text_request(target_paradigm, description) + TRANSLATE_REQUEST.format(
        source_paradigm=source_paradigm.upper(),
        target_paradigm=target_paradigm.upper(),
        code=source_code,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + NUMBERS_IN_TEXT_RULES},
        *fewshot_messages(target_paradigm, numbers_in_text=True),
        {"role": "user", "content": request},
    ]
    asked = (Instance({QUESTION_ARGUMENT: description}, result),)

    def score(code: str) -> Verdict:
        flaw = numbers_in_text_flaw(code)
        if flaw is not None:
            return Verdict(FAILED, flaw)
        if target_paradigm == "milp":
            try:
                milp_flaw = milp_code_flaw(unround(code))
            except SyntaxError as error:
                return Verdict(FAILED, f"syntax error: {error.msg}")
            if milp_flaw is not None:
                return Verdict(FAILED, milp_flaw)
        return score_candidate(family_name, spec, asked, code, check_solution=False)

    return _attempts(target_paradigm, problem_id, 0, messages, score, NUMBERS_MAX_TOKENS, teacher, first_attempt)


def formulate_pair_counterparts(
    pair_target: int, workers: int, families: list[str] | None, teacher: Teacher, min_unique: int = 230
) -> dict[str, int]:
    """Generate opposite-paradigm numbered answers until each family has at least `pair_target` paired train problems."""
    counts: dict[str, int] = {}
    with connect() as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        _require_solver("milp")
        _require_solver("cp")
        wanted = [
            f
            for f in (families or sorted(FAMILIES))
            if "milp" in FAMILIES[f].paradigms and "cp" in FAMILIES[f].paradigms
        ]
        labelled: dict[str, tuple] = {}
        based_on: dict[str, str] = {}
        target_by_key: dict[str, Paradigm] = {}
        for fam in wanted:
            existing_pairs = con.execute(
                """
                SELECT count(*) FROM (
                    SELECT c.problem_id FROM problem_samples.numbered_candidates c
                    JOIN problem_frameworks.problems p USING (problem_id)
                    WHERE p.source = 'generated' AND p.split = 'train' AND p.family = ?
                      AND c.outcome = 'passed' AND c.paradigm IN ('milp', 'cp')
                    GROUP BY c.problem_id HAVING count(DISTINCT c.paradigm) = 2
                )
                """,
                [fam],
            ).fetchone()[0]
            deficit = pair_target - existing_pairs
            if deficit <= 0:
                continue
            planned = int(deficit * 1.15) + 4
            m_only = con.execute(
                """
                SELECT d.problem_id, d.text, p.family, p.objective, p.constraints, d.true_optimum,
                       c.candidate_id, c.code,
                       coalesce((SELECT max(x.attempt) + 1 FROM problem_samples.numbered_candidates x
                                 WHERE x.problem_id = d.problem_id AND x.paradigm = 'cp'), 0)
                FROM problem_samples.numbered_descriptions d
                JOIN problem_frameworks.problems p USING (problem_id)
                JOIN problem_samples.numbered_candidates c ON c.problem_id = d.problem_id
                  AND c.paradigm = 'milp' AND c.outcome = 'passed'
                WHERE p.source = 'generated' AND p.split = 'train' AND p.family = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM problem_samples.numbered_candidates x
                      WHERE x.problem_id = d.problem_id AND x.paradigm = 'cp'
                  )
                QUALIFY row_number() OVER (PARTITION BY d.problem_id ORDER BY (c.based_on IS NOT NULL) DESC, c.attempt) = 1
                ORDER BY hash(d.problem_id)
                """,
                [fam],
            ).fetchall()
            c_only = con.execute(
                """
                SELECT d.problem_id, d.text, p.family, p.objective, p.constraints, d.true_optimum,
                       c.candidate_id, c.code,
                       coalesce((SELECT max(x.attempt) + 1 FROM problem_samples.numbered_candidates x
                                 WHERE x.problem_id = d.problem_id AND x.paradigm = 'milp'), 0)
                FROM problem_samples.numbered_descriptions d
                JOIN problem_frameworks.problems p USING (problem_id)
                JOIN problem_samples.numbered_candidates c ON c.problem_id = d.problem_id
                  AND c.paradigm = 'cp' AND c.outcome = 'passed'
                WHERE p.source = 'generated' AND p.split = 'train' AND p.family = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM problem_samples.numbered_candidates x
                      WHERE x.problem_id = d.problem_id AND x.paradigm = 'milp'
                  )
                QUALIFY row_number() OVER (PARTITION BY d.problem_id ORDER BY (c.based_on IS NOT NULL) DESC, c.attempt) = 1
                ORDER BY hash(d.problem_id)
                """,
                [fam],
            ).fetchall()
            take_m = min(planned, max(0, len(m_only) - min_unique))
            take_c = min(planned - take_m, max(0, len(c_only) - min_unique))
            logger.info(
                "%s: existing_pairs=%d deficit=%d -> translating %d MILP->CP and %d CP->MILP",
                fam,
                existing_pairs,
                deficit,
                take_m,
                take_c,
            )
            for src_par, dst_par, subset in (("milp", "cp", m_only[:take_m]), ("cp", "milp", c_only[:take_c])):
                for pid, text, family, objective, constraints, opt, src_cid, src_code, next_attempt in subset:
                    key = f"{dst_par}:{pid}"
                    based_on[key] = src_cid
                    target_by_key[key] = dst_par
                    labelled[key] = (
                        dst_par,
                        src_par,
                        pid,
                        text,
                        Spec(objective, tuple(json.loads(constraints))),
                        family,
                        Result(OPTIMAL, opt, None),
                        src_code,
                        teacher,
                        next_attempt,
                    )
        logger.info("Total counterpart jobs scheduled: %d", len(labelled))
        for candidates in run_jobs(formulate_pair_counterpart, labelled, workers):
            final = candidates[-1]
            dst_par = target_by_key.get(f"cp:{final.problem_id}") or target_by_key[f"milp:{final.problem_id}"]
            key = f"{dst_par}:{final.problem_id}"
            con.executemany(
                "INSERT INTO problem_samples.numbered_candidates (candidate_id, problem_id, paradigm, attempt, model,"
                " code, outcome, failure_reason, tokens_in, tokens_out, cost_usd, based_on)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    [
                        f"{dst_par}/{c.problem_id}-numbers-a{c.attempt}",
                        c.problem_id,
                        dst_par,
                        c.attempt,
                        c.model,
                        c.code,
                        c.outcome,
                        c.reason,
                        c.tokens_in,
                        c.tokens_out,
                        c.cost_usd,
                        based_on[key],
                    ]
                    for c in candidates
                ],
            )
            counts[final.outcome] = counts.get(final.outcome, 0) + 1
            logger.info("%s (%s): %s %s", final.problem_id, dst_par, final.outcome, (final.reason or "")[:160])
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paradigm", choices=PARADIGMS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES), help="repeatable; default all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="make verified formulations for the numbered problems")
    mode.add_argument("--numbers-in-text", action="store_true", help="rewrite them for the numbered stories")
    mode.add_argument("--pair-target", type=int, help="generate opposite-paradigm counterparts up to N pairs/family")
    parser.add_argument(
        "--teacher",
        default=DEFAULT_TEACHER.name,
        help="provider/model; none: with --verify, only re-check earlier answers",
    )
    parser.add_argument(
        "--hints",
        choices=HINT_MODES,
        default="off",
        help="add the family's hint (split, with --verify only: half the problems); not with --numbers-in-text",
    )
    args = parser.parse_args()
    provider, _, model = args.teacher.partition("/")
    if args.teacher != "none" and not (provider and model):
        parser.error(f"--teacher {args.teacher!r} is not provider/model")
    teacher = None if args.teacher == "none" else Teacher(provider, model)
    if args.pair_target is not None:
        if teacher is None:
            parser.error("--pair-target requires a real --teacher")
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        outcomes = formulate_pair_counterparts(args.pair_target, args.workers, args.family, teacher)
        logger.info("outcomes: %s", outcomes)
        return
    if args.paradigm is None or args.limit is None:
        parser.error("--paradigm and --limit are required unless --pair-target is set")
    if teacher is None and not args.verify:
        parser.error("--teacher none only re-checks earlier answers, so it needs --verify")
    if args.numbers_in_text and args.hints != "off":
        parser.error("--numbers-in-text rewrites a verified formulation and takes no --hints")
    if not args.verify and not args.numbers_in_text and args.hints == "split":
        parser.error("--hints split compares hinted and unhinted problems, so it needs --verify")
    if args.numbers_in_text and not (FEWSHOT_DIR / f"{args.paradigm}_numbers.yaml").exists():
        parser.error(f"--numbers-in-text has no worked examples for {args.paradigm}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.verify:
        outcomes = verify_pending(
            args.paradigm, args.limit, args.workers, teacher, hints=args.hints, families=args.family
        )
    elif args.numbers_in_text:
        outcomes = formulate_numbered_pending(args.paradigm, args.limit, args.workers, args.family, teacher)
    else:
        outcomes = formulate_pending(
            args.paradigm, args.limit, args.workers, families=args.family, teacher=teacher, hints=args.hints == "on"
        )
    logger.info("outcomes: %s", outcomes)


if __name__ == "__main__":
    main()
