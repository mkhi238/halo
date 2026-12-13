"""Export the final SFT set: train, val and test rows (markdown formulation, then verified code), plus the held-out
and GRPO case files. Supports `--mode data` (legacy Values:-block rows) and `--mode native` (native-prose SFT v3
from `numbered_descriptions` + `numbered_candidates` + optional verified `--outside-jsonl` rows).

Run: python -m src.posttraining.data.export_final --out-dir <fresh dir> [--mode native]
     [--outside-jsonl <path>] [--cp-cap N] [--workers 6]
"""

import argparse
import json
import logging
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from src.data.formulate.response_format import (
    ANSWER_PATTERN,
    QUESTION_ARGUMENT,
    SFT_SYSTEM_PROMPT,
    extract_code,
    format_answer,
    milp_code_flaw,
    numbers_in_text_flaw,
    numbers_in_text_request,
    unround,
    without_solution,
)
from src.data.formulate.score_candidate import PASSED, run_candidate, score_candidate
from src.data.generate_problem_framework.problem_types import Instance, Result
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import split_for
from src.data.store import database_path, open_read_only, write_export
from src.eval.benchmark_overlap import DescriptionIndex, benchmark_index
from src.eval.score_benchmarks import matches_answer
from src.posttraining.data.export_sft import build_export, data_in_code_row
from src.posttraining.data.final_set import NumberedPick, Pick, final_picks, final_split, numbered_picks, stable_order
from src.posttraining.data.formulation_text import text_flaws

logger = logging.getLogger(__name__)

SFT_FILES = {"train": "train_sft.jsonl", "val": "eval_sft.jsonl", "test": "test_sft.jsonl"}
CASE_FILES = {"heldout": "heldout.jsonl", "grpo": "grpo.jsonl"}
REQUEST_MARKER = "\n\nRequested paradigm:"


def _strip_request_footer(user_text: str) -> str:
    head, _, _ = user_text.partition(REQUEST_MARKER)
    return head.strip()


def _clean_native_code(code: str, paradigm: str) -> tuple[str | None, str | None]:
    """Apply unround/without_solution and hygiene checks; returns (clean_code, flaw_reason)."""
    try:
        cleaned = unround(code) if paradigm == "milp" else code
        cleaned = without_solution(cleaned)
    except (SyntaxError, ValueError) as error:
        return None, str(error)
    flaw = numbers_in_text_flaw(cleaned)
    if flaw is not None:
        return None, flaw
    if paradigm == "milp":
        milp_flaw = milp_code_flaw(cleaned)
        if milp_flaw is not None:
            return None, milp_flaw
    return cleaned, None


def _valid_markdown(text: str) -> str | None:
    flaws = {name: bad for name, bad in text_flaws(text).items() if bad}
    if not flaws:
        return None
    return f"formulation text flawed: {', '.join(sorted(flaws))}"


def build_row(
    con: duckdb.DuckDBPyConnection, pick: Pick, text: str
) -> tuple[dict, str, tuple[Instance, ...], Pick] | str:
    """The row, the code it answers with and the optimal instance that code must solve; or why it cannot be built."""
    built = data_in_code_row(con, pick.problem_id, pick.paradigm, pick.code, pick.family, pick.description)
    if isinstance(built, str):
        return built
    row, answer, asked = built
    try:
        answer = without_solution(answer)
    except ValueError as error:
        return str(error)
    row["prompt"][0]["content"] = SFT_SYSTEM_PROMPT
    row["prompt"][2]["content"] = f"{text}\n\n{format_answer(pick.paradigm, answer)}"
    row["true_optimum"] = asked[0].result.objective
    return row, answer, asked, pick


def build_native_row(
    pick: NumberedPick, text: str, reasoning: str | None = None
) -> tuple[dict, str, tuple[Instance, ...], NumberedPick] | str:
    """Build one native-prose synthetic row with hygiene checks, or return why it was dropped."""
    text_flaw = _valid_markdown(text)
    if text_flaw is not None:
        return text_flaw
    cleaned, flaw = _clean_native_code(pick.code, pick.paradigm)
    if flaw is not None or cleaned is None:
        return flaw or "invalid code"
    user_text = numbers_in_text_request(pick.paradigm, pick.description.strip())
    assistant_msg: dict[str, str] = {"role": "assistant", "content": f"{text.strip()}\n\n{format_answer(pick.paradigm, cleaned)}"}
    if reasoning:
        assistant_msg["reasoning_content"] = reasoning.strip()
    row = {
        "sample_id": f"{pick.paradigm}/{pick.problem_id}/numbers",
        "problem_id": pick.problem_id,
        "variant": 0,
        "paradigm": pick.paradigm,
        "family": pick.family,
        "source": "generated",
        "numbers_in_text": True,
        "rule_verified": pick.based_on is not None,
        "true_optimum": pick.true_optimum,
        "prompt": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            assistant_msg,
        ],
    }
    asked = (Instance({QUESTION_ARGUMENT: user_text}, Result(OPTIMAL, pick.true_optimum, None)),)
    return row, cleaned, asked, pick


def _normalize_outside_row(raw: dict) -> tuple[dict, str, str, float] | str:
    """Normalize an outside native-prose JSONL row and run hygiene checks; returns (row, description, code, optimum)."""
    paradigm = str(raw.get("paradigm", "milp")).lower()
    problem_id = str(raw["problem_id"])
    source = str(raw.get("source", "outside"))
    family = str(raw.get("family", source))
    sample_id = str(raw.get("sample_id", f"{paradigm}/{problem_id}/numbers"))
    raw_optimum = raw.get("true_optimum", raw.get("answer"))
    try:
        true_optimum = float(raw_optimum)
    except (TypeError, ValueError):
        return "outside row has non-numeric true_optimum"
    if not math.isfinite(true_optimum):
        return "outside row has non-finite true_optimum"

    if "prompt" in raw and len(raw["prompt"]) >= 3:
        user_raw = raw["prompt"][1]["content"]
        description = str(raw.get("description") or _strip_request_footer(user_raw)).strip()
        assistant = raw["prompt"][2]["content"]
        code = extract_code(assistant, paradigm)
        match = ANSWER_PATTERN.search(assistant)
        markdown = assistant[: match.start()].strip() if match is not None else ""
    else:
        description = str(raw.get("description", "")).strip()
        markdown = str(raw.get("formulation_text", "")).strip()
        code = raw.get("code")
    if not description:
        return "outside row has empty description"
    if code is None:
        return "outside row has no code in requested paradigm"
    text_flaw = _valid_markdown(markdown)
    if text_flaw is not None:
        return text_flaw
    cleaned, flaw = _clean_native_code(code, paradigm)
    if flaw is not None or cleaned is None:
        return flaw or "invalid code"

    user_text = numbers_in_text_request(paradigm, description)
    row = {
        "sample_id": sample_id,
        "problem_id": problem_id,
        "variant": int(raw.get("variant", 0)),
        "paradigm": paradigm,
        "family": family,
        "source": source,
        "numbers_in_text": True,
        "true_optimum": true_optimum,
        "prompt": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": f"{markdown}\n\n{format_answer(paradigm, cleaned)}"},
        ],
    }
    return row, description, cleaned, true_optimum


def _grade_outside(item: tuple[dict, str, str, float]) -> str | None:
    row, _, code, true_optimum = item
    user_text = row["prompt"][1]["content"]
    run = run_candidate(code, [{QUESTION_ARGUMENT: user_text}])
    if run.error is not None or len(run.results) != 1:
        return (run.error or "no result")[:80]
    entry = run.results[0]
    if "timeout" in entry:
        return "unverified: timeout"
    if "error" in entry or "ok" not in entry:
        return f"failed: {str(entry.get('error', entry))[:80]}"
    out = entry["ok"]
    if not isinstance(out, dict) or out.get("status") != OPTIMAL:
        return f"failed: returned {str(out)[:60]}"
    try:
        objective = float(out.get("objective"))
    except (TypeError, ValueError):
        return f"failed: non-numeric objective {out.get('objective')!r}"
    if not math.isfinite(objective) or not matches_answer(objective, true_optimum):
        return f"failed: objective {objective}, expected {true_optimum}"
    return None


def _unseen_description_index(con: duckdb.DuckDBPyConnection) -> DescriptionIndex:
    """Index of all non-train (val/test/eval/grpo) generated descriptions to block outside cross-split leakage."""
    unseen = DescriptionIndex()
    for table in ("descriptions", "numbered_descriptions"):
        for problem_id, recorded, text in con.execute(
            f"SELECT p.problem_id, p.split, d.text FROM problem_frameworks.problems p"
            f" JOIN problem_samples.{table} d USING (problem_id) WHERE p.source = 'generated'"
        ).fetchall():
            split = recorded or split_for(problem_id)
            resolved = final_split(problem_id) if split == "train" else split
            if resolved != "train":
                unseen.add(text, problem_id)
    return unseen


def build_final(con: duckdb.DuckDBPyConnection, workers: int) -> tuple[dict[str, list[dict]], dict]:
    """Every file's rows and the audit; each answer is re-run on its instance and dropped unless it passes."""
    picks, audit = final_picks(con)
    texts = {
        (problem_id, paradigm, candidate_id): text
        for problem_id, paradigm, candidate_id, text in con.execute(
            "SELECT problem_id, paradigm, candidate_id, text FROM problem_samples.formulation_texts"
        ).fetchall()
    }
    missing = sum((p.problem_id, p.paradigm, p.candidate_id) not in texts for p in picks)
    if missing:
        raise ValueError(f"{missing} chosen answers have no formulation text; run formulation_text first")
    dropped = Counter()
    built = []
    for pick in picks:
        item = build_row(con, pick, texts[pick.problem_id, pick.paradigm, pick.candidate_id])
        if isinstance(item, str):
            dropped[item] += 1
        else:
            built.append(item)

    def grade(item: tuple[dict, str, tuple[Instance, ...], Pick]) -> str | None:
        _, answer, asked, pick = item
        verdict = score_candidate(pick.family, pick.spec, asked, answer, check_solution=False)
        return None if verdict.outcome == PASSED else f"{verdict.outcome}: {verdict.reason}"

    rows: dict[str, list[dict]] = {name: [] for name in SFT_FILES}
    with ThreadPoolExecutor(workers) as pool:
        for (row, *_), failure in zip(built, pool.map(grade, built), strict=True):
            if failure is None:
                rows[final_split(row["problem_id"])].append(row)
            else:
                dropped[failure[:80]] += 1
    for name, split_rows in rows.items():
        split_rows.sort(key=lambda row: stable_order(row["sample_id"]))
        audit[f"{name}_rows_by_family_and_paradigm"] = dict(
            sorted(Counter(f"{row['family']} {row['paradigm']}" for row in split_rows).items())
        )
        audit[f"{name}_rows"] = len(split_rows)
    audit["dropped"] = dict(dropped)
    chosen = {(p.problem_id, p.paradigm) for p in picks}
    used = {p.problem_id for p in picks}
    audit["verified_train_not_used"] = dict(
        Counter(
            f"{paradigm} {'spare problem' if problem_id not in used else 'second paradigm'}"
            for problem_id, paradigm in con.execute(
                "SELECT v.problem_id, v.paradigm FROM problem_samples.verified_formulations v"
                " JOIN problem_frameworks.problems p USING (problem_id) WHERE p.split = 'train'"
            ).fetchall()
            if (problem_id, paradigm) not in chosen
        )
    )
    cases, _ = build_export(con)
    for name in CASE_FILES:
        for row in cases[name]:
            row["prompt"][0]["content"] = SFT_SYSTEM_PROMPT
        rows[name] = cases[name]
        audit[f"{name}_rows"] = len(cases[name])
    return rows, audit


def build_final_native(
    con: duckdb.DuckDBPyConnection,
    workers: int,
    outside_paths: tuple[Path, ...] = (),
    cp_cap: int | None = None,
    require_text: bool = True,
    pair_target: int = 0,
    with_reasoning: bool = False,
    max_outside_jaccard: float = 0.45,
) -> tuple[dict[str, list[dict]], dict]:
    """Build native-prose SFT splits from numbered_descriptions/candidates plus optional outside JSONLs."""
    picks, audit = numbered_picks(con, cp_cap=cp_cap, pair_target=pair_target)
    texts = {
        (problem_id, paradigm): text
        for problem_id, paradigm, text in con.execute(
            "SELECT problem_id, paradigm, text FROM problem_samples.formulation_texts"
        ).fetchall()
    }
    reasoning_map: dict[tuple[str, str], str] = {}
    if with_reasoning:
        has_rt = con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE schema_name = 'problem_samples' AND table_name = 'reasoning_traces'"
        ).fetchone()[0]
        if has_rt:
            reasoning_map = {
                (pid, par): txt
                for pid, par, txt in con.execute(
                    "SELECT problem_id, paradigm, text FROM problem_samples.reasoning_traces"
                ).fetchall()
            }
    missing = sum((p.problem_id, p.paradigm) not in texts for p in picks)
    if missing and require_text:
        raise ValueError(
            f"{missing} chosen numbered answers have no formulation text; run formulation_text --mode native first"
        )
    dropped = Counter()
    built_synth = []
    for pick in picks:
        text = texts.get((pick.problem_id, pick.paradigm))
        if text is None:
            dropped["missing formulation text"] += 1
            continue
        trace = reasoning_map.get((pick.problem_id, pick.paradigm)) if with_reasoning else None
        if with_reasoning and not trace:
            dropped["missing reasoning trace"] += 1
            continue
        item = build_native_row(pick, text, reasoning=trace)
        if isinstance(item, str):
            dropped[item] += 1
        else:
            built_synth.append(item)

    def grade_synth(item: tuple[dict, str, tuple[Instance, ...], NumberedPick]) -> str | None:
        _, answer, asked, pick = item
        verdict = score_candidate(pick.family, pick.spec, asked, answer, check_solution=False)
        return None if verdict.outcome == PASSED else f"{verdict.outcome}: {verdict.reason}"

    rows: dict[str, list[dict]] = {name: [] for name in SFT_FILES}
    with ThreadPoolExecutor(workers) as pool:
        for (row, *_), failure in zip(built_synth, pool.map(grade_synth, built_synth), strict=True):
            if failure is None:
                rows[final_split(row["problem_id"])].append(row)
            else:
                dropped[failure[:80]] += 1

    outside_bench_overlap = Counter()
    outside_jaccard_overlap = Counter()
    outside_cross_split = 0
    if outside_paths:
        benchmarks, _ = benchmark_index(con)
        unseen = _unseen_description_index(con)
        seen_ids = {r["problem_id"] for split_rows in rows.values() for r in split_rows}
        parsed_outside: list[tuple[dict, str, str, float]] = []
        for path in outside_paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                normalized = _normalize_outside_row(json.loads(line))
                if isinstance(normalized, str):
                    dropped[f"outside: {normalized}"] += 1
                    continue
                row, description, *_ = normalized
                if with_reasoning:
                    trace = reasoning_map.get((row["problem_id"], row["paradigm"]))
                    if not trace:
                        dropped["outside: missing reasoning trace"] += 1
                        continue
                    row["prompt"][2]["reasoning_content"] = trace.strip()
                if row["problem_id"] in seen_ids:
                    dropped["outside: duplicate problem_id"] += 1
                    continue
                matches = benchmarks.find(description)
                if matches:
                    outside_bench_overlap.update(matches)
                    continue
                if max_outside_jaccard < 1.0:
                    jmatches = benchmarks.find_word_overlap(description, min_jaccard=max_outside_jaccard)
                    if jmatches:
                        outside_jaccard_overlap.update(jmatches)
                        continue
                seen_ids.add(row["problem_id"])
                if final_split(row["problem_id"]) != "train":
                    unseen.add(description, row["problem_id"])
                parsed_outside.append(normalized)
        filtered_outside = []
        for item in parsed_outside:
            row, description, *_ = item
            if final_split(row["problem_id"]) == "train" and unseen.find(description):
                outside_cross_split += 1
                continue
            filtered_outside.append(item)
        with ThreadPoolExecutor(workers) as pool:
            for (row, *_), failure in zip(filtered_outside, pool.map(_grade_outside, filtered_outside), strict=True):
                if failure is None:
                    rows[final_split(row["problem_id"])].append(row)
                else:
                    dropped[f"outside: {failure[:80]}"] += 1

    audit["mode"] = "native"
    audit["cp_cap"] = cp_cap
    audit["pair_target"] = pair_target
    audit["with_reasoning"] = with_reasoning
    audit["max_outside_jaccard"] = max_outside_jaccard
    audit["excluded_outside_benchmark_overlap_by_table"] = dict(outside_bench_overlap)
    audit["excluded_outside_jaccard_overlap_by_table"] = dict(outside_jaccard_overlap)
    audit["excluded_outside_cross_split_overlap_problems"] = outside_cross_split
    for name, split_rows in rows.items():
        split_rows.sort(key=lambda row: stable_order(row["sample_id"]))
        audit[f"{name}_rows_by_family_and_paradigm"] = dict(
            sorted(Counter(f"{row['family']} {row['paradigm']}" for row in split_rows).items())
        )
        audit[f"{name}_rows_by_source"] = dict(sorted(Counter(row["source"] for row in split_rows).items()))
        audit[f"{name}_rows"] = len(split_rows)
    audit["dropped"] = dict(dropped)

    cases, _ = build_export(con)
    for name in CASE_FILES:
        for row in cases[name]:
            row["prompt"][0]["content"] = SFT_SYSTEM_PROMPT
        rows[name] = cases[name]
        audit[f"{name}_rows"] = len(cases[name])
    return rows, audit


def export_final(
    db_path: Path,
    output_dir: Path,
    workers: int,
    mode: str = "data",
    outside_paths: tuple[Path, ...] = (),
    cp_cap: int | None = None,
    require_text: bool = True,
    pair_target: int = 0,
    with_reasoning: bool = False,
    max_outside_jaccard: float = 0.45,
) -> dict:
    """Write all JSONL files and the audit to a fresh directory."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with open_read_only(db_path) as con:
        if mode == "native":
            rows, audit = build_final_native(
                con,
                workers,
                outside_paths,
                cp_cap,
                require_text,
                pair_target=pair_target,
                with_reasoning=with_reasoning,
                max_outside_jaccard=max_outside_jaccard,
            )
        else:
            rows, audit = build_final(con, workers)
    write_export({file_name: rows[name] for name, file_name in (SFT_FILES | CASE_FILES).items()}, audit, output_dir)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("data", "native"), default="data")
    parser.add_argument("--outside-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--cp-cap", type=int, help="cap synthetic CP picks in native mode")
    parser.add_argument("--pair-target", type=int, default=0, help="paired MILP+CP problems per integer family")
    parser.add_argument("--with-reasoning", action="store_true", help="attach CoT reasoning_content to assistant turns")
    parser.add_argument("--max-outside-jaccard", type=float, default=0.45, help="drop outside rows >= word-Jaccard")
    parser.add_argument("--skip-missing-text", action="store_true", help="skip native rows lacking formulation_texts")
    parser.add_argument("--workers", type=int, default=6, help="threads re-running the answers")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    audit = export_final(
        args.db,
        args.out_dir,
        args.workers,
        mode=args.mode,
        outside_paths=tuple(args.outside_jsonl),
        cp_cap=args.cp_cap,
        require_text=not args.skip_missing_text,
        pair_target=args.pair_target,
        with_reasoning=args.with_reasoning,
        max_outside_jaccard=args.max_outside_jaccard,
    )
    logger.info("%s", json.dumps({k: v for k, v in audit.items() if "by_family" not in k}, indent=1))


if __name__ == "__main__":
    main()
