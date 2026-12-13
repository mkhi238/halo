"""Task-behaviour scores of a model's answers to the SFT test rows: each answer re-run, and the rates over all."""

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from src.data.formulate.response_format import ANSWER_PATTERN, FORMULATION_HEADINGS, extract_code
from src.data.formulate.score_candidate import WHOLE_RUN_TIMEOUT, run_candidate
from src.eval.score_benchmarks import matches_answer

STATED_VALUE = re.compile(r"^- `([A-Za-z_]\w*)` = (.+)$", re.M)


@dataclass(frozen=True)
class Verdict:
    sample_id: str
    family: str
    paradigm: str
    has_headings: bool
    has_tags: bool
    right_paradigm: bool
    ran: bool
    timed_out: bool
    optimal_status: bool
    passed: bool
    passed_with_values: bool
    truncated: bool
    completion_tokens: int
    reason: str | None


def stated_values(question: str) -> dict:
    """The named values a test statement lists under `Values:`, parsed from their JSON."""
    _, found, block = question.partition("Values:")
    if not found:
        raise ValueError("test statement has no Values: block")
    return {name: json.loads(value) for name, value in STATED_VALUE.findall(block)}


def _run(code: str, data: dict, true_optimum: float) -> dict:
    """One call of the candidate's solve on data: why it failed, and how far it got."""
    run = run_candidate(code, [data])
    if run.error is not None or len(run.results) != 1:
        return {"reason": (run.error or "no result")[:300], "timed_out": run.error == WHOLE_RUN_TIMEOUT}
    result = run.results[0]
    if "timeout" in result:
        return {"reason": "timeout", "timed_out": True}
    if "error" in result:
        return {"reason": f"error: {str(result['error'])[:300]}"}
    out = result.get("ok")
    if not isinstance(out, dict) or out.get("status") != "optimal":
        return {"reason": f"returned {str(out)[:200]}", "ran": True}
    try:
        objective = float(out.get("objective"))
    except (TypeError, ValueError):
        return {"reason": f"objective {out.get('objective')!r}", "ran": True, "optimal": True}
    passed = matches_answer(objective, true_optimum)
    reason = None if passed else f"objective {objective}, expected {true_optimum}"
    return {"reason": reason, "ran": True, "optimal": True, "passed": passed}


def grade(row: dict, answer: dict) -> Verdict:
    """One answer: its form, whether its code returns the stored optimum when called as the prompt states, and
    whether it does when the stated values are also passed by name, which a model ignoring the contract reads."""
    text = answer["text"]
    paradigm = row["paradigm"]
    tags = ANSWER_PATTERN.search(text)
    form = {
        "has_headings": all(heading in text for heading in FORMULATION_HEADINGS),
        "has_tags": tags is not None,
        "right_paradigm": tags is not None and tags.group(1).lower() == paradigm,
        "truncated": answer["finish_reason"] == "length",
        "completion_tokens": answer["completion_tokens"],
    }
    code = extract_code(text, paradigm)
    if code is None:
        outcome, with_values = {"reason": "no code in the requested paradigm"}, {}
    else:
        question = row["prompt"][1]["content"]
        true_optimum = float(row["true_optimum"])
        outcome = _run(code, {"question": question}, true_optimum)
        with_values = (
            outcome
            if outcome.get("ran") or outcome.get("timed_out") or "Values:" not in question
            else _run(code, stated_values(question) | {"question": question}, true_optimum)
        )
    return Verdict(
        row["sample_id"],
        row["family"],
        paradigm,
        **form,
        ran=outcome.get("ran", False),
        timed_out=outcome.get("timed_out", False),
        optimal_status=outcome.get("optimal", False),
        passed=outcome.get("passed", False),
        passed_with_values=with_values.get("passed", False),
        reason=outcome["reason"],
    )


def grade_all(rows: list[dict], answers: dict[str, dict], workers: int) -> list[Verdict]:
    """Every test row's verdict; a row without an answer raises."""
    if missing := [row["sample_id"] for row in rows if row["sample_id"] not in answers]:
        raise ValueError(f"{len(missing)} test rows have no answer, e.g. {missing[0]}")
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda row: grade(row, answers[row["sample_id"]]), rows))


def summarize(verdicts: list[Verdict]) -> dict[str, float]:
    """MLflow metrics: counts and rates over all answers, pass rate per paradigm and per family."""
    total = len(verdicts)
    rows = [asdict(v) for v in verdicts]
    metrics: dict[str, float] = {
        "test/num_passed": sum(v.passed for v in verdicts),
        "test/num_passed_with_values": sum(v.passed_with_values for v in verdicts),
        "test/num_rows": total,
    }
    for flag in (
        "passed",
        "passed_with_values",
        "has_headings",
        "has_tags",
        "right_paradigm",
        "ran",
        "timed_out",
        "optimal_status",
        "truncated",
    ):
        metrics[f"test/{flag}_rate"] = sum(r[flag] for r in rows) / total
    metrics["test/mean_completion_tokens"] = sum(v.completion_tokens for v in verdicts) / total
    groups: dict[str, list[bool]] = defaultdict(list)
    for v in verdicts:
        groups[f"test/paradigm/{v.paradigm}_pass_rate"].append(v.passed)
        groups[f"test/family/{v.family}_pass_rate"].append(v.passed)
    metrics |= {key: sum(flags) / len(flags) for key, flags in sorted(groups.items())}
    return metrics


def common_failures(verdicts: list[Verdict], top: int = 8) -> list[tuple[str, int]]:
    """The commonest failure reasons, numbers stripped so like failures group."""
    return Counter(
        "".join(c if not c.isdigit() else "#" for c in v.reason)[:120] for v in verdicts if v.reason
    ).most_common(top)
