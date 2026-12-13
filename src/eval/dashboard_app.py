"""Local 5-page evaluation dashboard & read-only DuckDB explorer (DuckDB read-only + MLflow SQLite read-only).

Run: python -m src.eval.dashboard_app [--port 5050] [--db PATH] [--mlflow PATH]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import duckdb

from src.data.store import data_root, database_path, open_read_only
from src.eval.benchmark_dashboard import COMBINED_HARD, EXPERIMENT, KEY_TRAIN_PARAMS, RESULT_SCHEMAS, model_family

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5050
DEFAULT_MLFLOW_URL = "http://127.0.0.1:5000/#/experiments/1"

BENCHMARK_ROWS = (
    ("industryor", "IndustryOR", False),
    ("mamo_complex", "Mamo-Complex", False),
    ("optmath_bench", "OptMATH", False),
    ("combined_3_hard", "Combined (3 Hard) — Micro", True),
    ("macro_3_hard", "Macro Avg (3 Hard)", True),
    ("logior", "LogiOR", False),
    ("mamo_easylp", "Mamo-Easy", False),
    ("nl4opt", "NL4Opt", False),
    ("all", "Combined (All 6) — Micro", True),
    ("macro_all", "Macro Avg (All 6)", True),
    ("our_test_set", "Our Test Set", True),
)
MACRO_KEYS = frozenset({"macro_3_hard", "macro_all"})
BENCHMARK_LABELS = {key: label for key, label, _ in BENCHMARK_ROWS}
BENCHMARK_LABELS["mamo_complexlp"] = "Mamo-Complex (197)"
PUBLIC_BENCHMARK_KEYS = ("industryor", "mamo_complex", "optmath_bench", "logior", "mamo_easylp", "nl4opt")
PRIMARY_SLOTS = (
    ("gemma_base", "gemma", "base", "Gemma Base"),
    ("gemma_sft", "gemma", "sft", "Gemma SFT"),
    ("nemotron_base", "nemotron", "base", "Nemotron Base"),
    ("nemotron_sft", "nemotron", "sft", "Nemotron SFT"),
)
TRACEBACK_ERROR_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception):")
VERSION_TAG_RE = re.compile(r"(?:^|[-_])([rv])(\d+)(?:$|[-_])", re.IGNORECASE)
TRAIN_LOSS_KEYS = ("train/loss", "loss", "train_loss")
EVAL_LOSS_KEYS = ("eval/loss", "eval_loss")
LEADING_SQL_COMMENT_RE = re.compile(r"^(?:\s*(?:--[^\n]*(?:\n|$)|/\*[\s\S]*?\*/))+")
FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|"
    r"PRAGMA|CALL|SET|TRUNCATE|MERGE|VACUUM|CHECKPOINT|EXECUTE|PREPARE)\b",
    re.IGNORECASE,
)
DEFAULT_PREVIEW_LIMIT = 25
DEFAULT_QUERY_LIMIT = 500
MAX_QUERY_LIMIT = 10000


def classify_row_error(result: str, reason: str | None) -> str:
    """Classify one graded row into passed, unverified, format_error, crash, false_infeasible, or wrong_objective."""
    if result == "passed":
        return "passed"
    if result == "unverified":
        return "unverified"
    text = (reason or "").strip()
    if "not in the required" in text:
        return "format_error"
    if (
        text.startswith(("error:", "load:", "crash:", "rejected:"))
        or "Traceback" in text
        or TRACEBACK_ERROR_RE.search(text)
    ):
        return "crash"
    if text.startswith(("bad return value:", "objective not a number")):
        return "false_infeasible"
    return "wrong_objective"


def compute_breakdown(counts: dict[str, int]) -> dict[str, Any]:
    """Compute exact pass, coverage, execution, precision-on-executable, and error rates from category counts."""
    passed = counts.get("passed", 0)
    format_error = counts.get("format_error", 0)
    crash = counts.get("crash", 0)
    false_infeasible = counts.get("false_infeasible", 0)
    wrong_objective = counts.get("wrong_objective", 0)
    unverified = counts.get("unverified", 0)
    failed = format_error + crash + false_infeasible + wrong_objective
    decided = passed + failed
    total = decided + unverified
    executable = passed + false_infeasible + wrong_objective
    return {
        "passed": passed,
        "failed": failed,
        "unverified": unverified,
        "total": total,
        "decided": decided,
        "executable": executable,
        "format_error": format_error,
        "crash": crash,
        "false_infeasible": false_infeasible,
        "wrong_objective": wrong_objective,
        "pass_rate": passed / decided if decided else None,
        "coverage_rate": (total - format_error - unverified) / total if total else None,
        "execution_rate": (total - crash) / total if total else None,
        "precision_on_executable": passed / executable if executable else None,
        "crash_rate": crash / total if total else None,
        "false_infeasible_rate": false_infeasible / total if total else None,
        "wrong_objective_rate": wrong_objective / total if total else None,
        "format_error_rate": format_error / total if total else None,
        "unverified_rate": unverified / total if total else None,
    }


def _version_rank(name: str, stage: str) -> tuple[int, int]:
    lower = name.lower()
    if stage == "base":
        return (1 if "thinking" in lower else 0, 0)
    best_v, best_r = 0, 0
    for kind, num_str in VERSION_TAG_RE.findall(lower):
        num = int(num_str)
        if kind == "v":
            best_v = max(best_v, num)
        else:
            best_r = max(best_r, num)
    return (max(best_v, best_r), 1 if best_v >= best_r and best_v > 0 else 0)


def _run_rank(run: dict[str, Any]) -> tuple[Any, ...]:
    ver, prefer_v = _version_rank(run["run_id"], run["stage"])
    return (
        0 if run["superseded"] else 1,
        ver,
        prefer_v,
        1 if "mamo_complex" in run["current_benchmarks"] else 0,
        run["updated_at"],
        run["run_id"],
    )


def _table_columns(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> set[str]:
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = ? AND table_name = ?",
        [schema, table],
    ).fetchall()
    return {row[0] for row in rows}


def load_duckdb_runs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Load all MILP benchmark runs from evals.milp and sft.milp with error breakdowns and per-problem verdicts."""
    has_marks = con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE schema_name = 'evals' AND table_name = 'superseded'"
    ).fetchone()[0]
    marks = (
        con.execute("SELECT result_schema, run_id, benchmark FROM evals.superseded").fetchall() if has_marks else []
    )
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for schema, stage in RESULT_SCHEMAS.items():
        cols = _table_columns(con, schema, "milp")
        if not cols:
            continue
        pid_expr = "problem_id" if "problem_id" in cols else "NULL"
        reason_expr = "reason" if "reason" in cols else "NULL"
        ts_expr = "CAST(updated_at AS VARCHAR)" if "updated_at" in cols else "''"
        query = f"SELECT run_id, model, benchmark, {pid_expr}, result, {reason_expr}, {ts_expr} FROM {schema}.milp"
        for run_id, model, benchmark, problem_id, result, reason, updated_at in con.execute(query).fetchall():
            try:
                family = model_family(model)
            except ValueError:
                continue
            entry = runs.setdefault(
                (schema, run_id),
                {
                    "schema": schema,
                    "stage": stage,
                    "family": family,
                    "run_id": run_id,
                    "model": model,
                    "updated_at": "",
                    "counts": defaultdict(Counter),
                    "by_problem": defaultdict(dict),
                },
            )
            if updated_at and updated_at > entry["updated_at"]:
                entry["updated_at"] = updated_at
            category = classify_row_error(result, reason)
            entry["counts"][benchmark][category] += 1
            if problem_id is not None:
                entry["by_problem"][benchmark][problem_id] = (result, category)

    output: list[dict[str, Any]] = []
    for run in runs.values():
        own = [(r, b) for s, r, b in marks if s == run["schema"] and r in (None, run["run_id"])]
        run["superseded"] = any(r is not None and b is None for r, b in own)
        sup_benches = {b for _, b in own if b is not None}
        run["superseded_benchmarks"] = sorted(sup_benches)
        current_benches = sorted(b for b in run["counts"] if b not in sup_benches)
        run["current_benchmarks"] = current_benches

        breakdowns: dict[str, dict[str, Any]] = {}
        hard_counts: Counter[str] = Counter()
        all_counts: Counter[str] = Counter()
        hard_rates: list[float] = []
        all_rates: list[float] = []
        for bench, cat_counts in run["counts"].items():
            bd = compute_breakdown(cat_counts)
            breakdowns[bench] = bd
            if bench not in sup_benches:
                all_counts.update(cat_counts)
                if bd["pass_rate"] is not None:
                    all_rates.append(bd["pass_rate"])
                if bench in COMBINED_HARD:
                    hard_counts.update(cat_counts)
                    if bd["pass_rate"] is not None:
                        hard_rates.append(bd["pass_rate"])
        if hard_counts:
            breakdowns["combined_3_hard"] = compute_breakdown(hard_counts)
        if all_counts:
            breakdowns["all"] = compute_breakdown(all_counts)
        run["breakdowns"] = breakdowns
        run["macro_rates"] = {
            "macro_3_hard": sum(hard_rates) / len(hard_rates) if hard_rates else None,
            "macro_all": sum(all_rates) / len(all_rates) if all_rates else None,
        }
        output.append(run)
    return sorted(output, key=_run_rank, reverse=True)


def select_primary_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    """Pick the single best run for each of the 4 model slots, preferring non-superseded and newer versions."""
    selected: dict[str, dict[str, Any] | None] = {}
    for slot_key, family, stage, _ in PRIMARY_SLOTS:
        candidates = [r for r in runs if r["family"] == family and r["stage"] == stage]
        candidates.sort(key=_run_rank, reverse=True)
        selected[slot_key] = candidates[0] if candidates else None
    return selected


def compute_paired_diff(base_run: dict[str, Any] | None, sft_run: dict[str, Any] | None) -> dict[str, Any]:
    """Compute paired 2x2 counts (both_pass, sft_gain, sft_regression, both_fail) across shared problems."""
    if base_run is None or sft_run is None:
        return {
            "base_run_id": base_run["run_id"] if base_run else None,
            "sft_run_id": sft_run["run_id"] if sft_run else None,
            "rows": [],
            "combined_3_hard": None,
            "total": None,
        }
    sup = set(base_run["superseded_benchmarks"]) | set(sft_run["superseded_benchmarks"])
    shared = set(base_run["by_problem"]) & set(sft_run["by_problem"])
    ordered = [b for b in PUBLIC_BENCHMARK_KEYS if b in shared and b not in sup]
    if "mamo_complex" not in ordered and "mamo_complexlp" in shared:
        ordered.append("mamo_complexlp")

    rows: list[dict[str, Any]] = []
    hard_acc: Counter[str] = Counter()
    total_acc: Counter[str] = Counter()
    for bench in ordered:
        b_map = base_run["by_problem"][bench]
        s_map = sft_run["by_problem"][bench]
        pids = sorted(set(b_map) & set(s_map))
        if not pids:
            continue
        counts: Counter[str] = Counter()
        reg_modes: Counter[str] = Counter()
        gain_modes: Counter[str] = Counter()
        for pid in pids:
            b_res, b_cat = b_map[pid]
            s_res, s_cat = s_map[pid]
            bp, sp = b_res == "passed", s_res == "passed"
            if bp and sp:
                counts["both_pass"] += 1
            elif not bp and sp:
                counts["sft_gain"] += 1
                gain_modes[b_cat] += 1
            elif bp and not sp:
                counts["sft_regression"] += 1
                reg_modes[s_cat] += 1
            else:
                counts["both_fail"] += 1
        row = {
            "benchmark": bench,
            "label": BENCHMARK_LABELS.get(bench, bench),
            "legacy": bench in sup,
            "n": len(pids),
            "both_pass": counts["both_pass"],
            "sft_gain": counts["sft_gain"],
            "sft_regression": counts["sft_regression"],
            "both_fail": counts["both_fail"],
            "net_delta": counts["sft_gain"] - counts["sft_regression"],
            "regression_modes": dict(reg_modes),
            "gain_modes": dict(gain_modes),
        }
        rows.append(row)
        total_acc.update(counts)
        total_acc["n"] += len(pids)
        if bench in COMBINED_HARD:
            hard_acc.update(counts)
            hard_acc["n"] += len(pids)

    def _agg(label: str, acc: Counter[str]) -> dict[str, Any] | None:
        if not acc["n"]:
            return None
        return {
            "label": label,
            "n": acc["n"],
            "both_pass": acc["both_pass"],
            "sft_gain": acc["sft_gain"],
            "sft_regression": acc["sft_regression"],
            "both_fail": acc["both_fail"],
            "net_delta": acc["sft_gain"] - acc["sft_regression"],
        }

    return {
        "base_run_id": base_run["run_id"],
        "sft_run_id": sft_run["run_id"],
        "rows": rows,
        "combined_3_hard": _agg("Combined (3 Hard)", hard_acc),
        "total": _agg("Total Shared", total_acc),
    }


def _mlflow_run_family(name: str) -> str | None:
    lower = name.lower()
    if "gemma" in lower:
        return "gemma"
    if "nemotron" in lower:
        return "nemotron"
    return None


def _effective_batch_size(params: dict[str, str], repro: dict[str, str]) -> int | None:
    try:
        bs = int(float(params["per_device_train_batch_size"]))
        ga = int(float(params["gradient_accumulation_steps"]))
    except (KeyError, TypeError, ValueError):
        return None
    gpus = 1
    for raw in (repro.get("gpus"), params.get("world_size")):
        if raw is not None:
            try:
                gpus = max(1, int(float(raw)))
                break
            except ValueError:
                pass
    return bs * ga * gpus


def load_mlflow_data(mlflow_path: Path) -> dict[str, Any]:
    """Read loss curves, test-set metrics, hyperparameters, and repro tags from local MLflow SQLite (read-only)."""
    empty: dict[str, Any] = {
        "loss_curves": [],
        "test_runs": [],
        "test_set_slots": {slot: None for slot, *_ in PRIMARY_SLOTS},
        "run_metadata": [],
    }
    if not mlflow_path.is_file():
        return empty
    con = sqlite3.connect(f"file:{mlflow_path}?mode=ro", uri=True)
    try:
        exp_row = con.execute("SELECT experiment_id FROM experiments WHERE name = ?", (EXPERIMENT,)).fetchone()
        if exp_row is None:
            return empty
        exp_id = exp_row[0]
        has_params = (
            con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'params'").fetchone() is not None
        )
        runs = con.execute(
            "SELECT run_uuid, name, status, start_time FROM runs"
            " WHERE experiment_id = ? AND lifecycle_stage = 'active' ORDER BY start_time",
            (exp_id,),
        ).fetchall()
        bench_uuids = {
            uuid
            for (uuid,) in con.execute(
                "SELECT run_uuid FROM tags WHERE key = 'bench.kind' AND value = 'benchmark'"
            ).fetchall()
        }
        loss_curves: list[dict[str, Any]] = []
        test_runs: list[dict[str, Any]] = []
        run_metadata: list[dict[str, Any]] = []
        slot_candidates: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = defaultdict(list)

        for uuid, name, status, start_time in runs:
            if uuid in bench_uuids or name.startswith(("bench/", "superseded/bench/")):
                continue
            family = _mlflow_run_family(name)
            all_params = (
                dict(con.execute("SELECT key, value FROM params WHERE run_uuid = ?", (uuid,)).fetchall())
                if has_params
                else {}
            )
            key_params = {k: all_params[k] for k in KEY_TRAIN_PARAMS if k in all_params}
            repro_tags = {
                k.removeprefix("repro."): v
                for k, v in con.execute(
                    "SELECT key, value FROM tags WHERE run_uuid = ? AND key LIKE 'repro.%'", (uuid,)
                ).fetchall()
            }
            eff_bs = _effective_batch_size(all_params, repro_tags)
            run_metadata.append(
                {
                    "run_name": name,
                    "run_uuid": uuid,
                    "family": family,
                    "status": status,
                    "params": key_params,
                    "repro": repro_tags,
                    "effective_batch_size": eff_bs,
                }
            )
            raw_metrics = con.execute(
                "SELECT key, step, value, timestamp FROM metrics WHERE run_uuid = ? ORDER BY timestamp ASC",
                (uuid,),
            ).fetchall()
            latest_by_key_step: dict[str, dict[int, float]] = defaultdict(dict)
            for key, step, value, _ in raw_metrics:
                latest_by_key_step[key][int(step)] = float(value)

            train_key = next((k for k in TRAIN_LOSS_KEYS if k in latest_by_key_step), None)
            eval_key = next((k for k in EVAL_LOSS_KEYS if k in latest_by_key_step), None)
            if train_key or eval_key:
                loss_curves.append(
                    {
                        "run_name": name,
                        "run_uuid": uuid,
                        "family": family,
                        "status": status,
                        "train_loss": (
                            [{"step": s, "value": v} for s, v in sorted(latest_by_key_step[train_key].items())]
                            if train_key
                            else []
                        ),
                        "eval_loss": (
                            [{"step": s, "value": v} for s, v in sorted(latest_by_key_step[eval_key].items())]
                            if eval_key
                            else []
                        ),
                    }
                )

            test_steps = sorted(latest_by_key_step.get("test/passed_rate", {}))
            for step in test_steps:
                families = {
                    k.removeprefix("test/family/").removesuffix("_pass_rate"): vals[step]
                    for k, vals in latest_by_key_step.items()
                    if k.startswith("test/family/") and k.endswith("_pass_rate") and step in vals
                }
                entry = {
                    "run_name": name,
                    "run_uuid": uuid,
                    "family": family,
                    "step": step,
                    "passed_rate": latest_by_key_step.get("test/passed_rate", {}).get(step),
                    "passed_with_values_rate": latest_by_key_step.get("test/passed_with_values_rate", {}).get(step),
                    "num_passed": latest_by_key_step.get("test/num_passed", {}).get(step),
                    "num_rows": latest_by_key_step.get("test/num_rows", {}).get(step),
                    "milp_pass_rate": latest_by_key_step.get("test/paradigm/milp_pass_rate", {}).get(step),
                    "cp_pass_rate": latest_by_key_step.get("test/paradigm/cp_pass_rate", {}).get(step),
                    "ran_rate": latest_by_key_step.get("test/ran_rate", {}).get(step),
                    "optimal_status_rate": latest_by_key_step.get("test/optimal_status_rate", {}).get(step),
                    "has_tags_rate": latest_by_key_step.get("test/has_tags_rate", {}).get(step),
                    "has_headings_rate": latest_by_key_step.get("test/has_headings_rate", {}).get(step),
                    "mean_completion_tokens": latest_by_key_step.get("test/mean_completion_tokens", {}).get(step),
                    "families": dict(sorted(families.items())),
                }
                test_runs.append(entry)
                if family is None:
                    continue
                if step == 0:
                    slot = f"{family}_base"
                    rank = (1 if "thinking" in name.lower() else 0, start_time or 0, name)
                    slot_candidates[slot].append((rank, entry))
                elif "base" not in name.lower():
                    slot = f"{family}_sft"
                    ver, prefer_v = _version_rank(name, "sft")
                    rank = (ver, prefer_v, step, start_time or 0, name)
                    slot_candidates[slot].append((rank, entry))
    finally:
        con.close()

    test_set_slots: dict[str, dict[str, Any] | None] = {}
    for slot_key, *_ in PRIMARY_SLOTS:
        cands = slot_candidates.get(slot_key, [])
        cands.sort(key=lambda pair: pair[0], reverse=True)
        test_set_slots[slot_key] = cands[0][1] if cands else None
    return {
        "loss_curves": loss_curves,
        "test_runs": test_runs,
        "test_set_slots": test_set_slots,
        "run_metadata": run_metadata,
    }


@contextmanager
def _read_duckdb(db_path: Path):
    """Open DuckDB strictly read-only per request, falling back to a read-only snapshot if a live writer holds a lock."""
    try:
        con = duckdb.connect(str(db_path), read_only=True)
    except duckdb.IOException:
        with open_read_only(db_path) as con:
            yield con
        return
    try:
        yield con
    finally:
        con.close()


def _json_cell(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, bytes | bytearray):
        return value.decode("utf-8", errors="replace")
    return str(value)


def validate_readonly_sql(sql: str) -> str:
    """Validate that sql is a single SELECT/WITH query with no mutating or file-IO keywords."""
    stripped = sql.strip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()
    if not stripped:
        raise ValueError("SQL query is empty")
    if ";" in stripped:
        raise ValueError("only a single SELECT statement is allowed")
    without_comments = LEADING_SQL_COMMENT_RE.sub("", stripped).lstrip()
    head = without_comments.split(None, 1)[0].upper() if without_comments else ""
    if head not in {"SELECT", "WITH"}:
        raise ValueError("only SELECT (or WITH ... SELECT) queries are permitted")
    if FORBIDDEN_SQL_RE.search(without_comments):
        raise ValueError("query contains a disallowed write, DDL, or file-IO keyword")
    return stripped


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def list_duckdb_tables(db_path: Path) -> dict[str, Any]:
    """List every schema and table in DuckDB with exact row counts and column definitions (read-only)."""
    schemas_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with _read_duckdb(db_path) as con:
        col_rows = con.execute(
            "SELECT table_schema, table_name, column_name, data_type"
            " FROM information_schema.columns ORDER BY table_schema, table_name, ordinal_position"
        ).fetchall()
        cols_by_table: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for schema, table, col_name, dtype in col_rows:
            cols_by_table[(schema, table)].append({"name": col_name, "type": dtype})
        tables = con.execute(
            "SELECT schema_name, table_name FROM duckdb_tables() WHERE NOT internal ORDER BY schema_name, table_name"
        ).fetchall()
        for schema, table in tables:
            ident = f"{_quote_ident(schema)}.{_quote_ident(table)}"
            row_count = int(con.execute(f"SELECT count(*) FROM {ident}").fetchone()[0])
            schemas_map[schema].append(
                {
                    "schema": schema,
                    "name": table,
                    "row_count": row_count,
                    "columns": cols_by_table[(schema, table)],
                }
            )
    return {
        "schemas": [{"schema": s, "tables": tbls} for s, tbls in sorted(schemas_map.items())],
    }


def preview_duckdb_table(db_path: Path, schema: str, table: str, limit: int = DEFAULT_PREVIEW_LIMIT) -> dict[str, Any]:
    """Return column names, sample rows, and total row count for a validated schema.table (read-only)."""
    capped = max(1, min(int(limit), MAX_QUERY_LIMIT))
    with _read_duckdb(db_path) as con:
        exists = con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE NOT internal AND schema_name = ? AND table_name = ?",
            [schema, table],
        ).fetchone()[0]
        if not exists:
            raise ValueError(f"unknown table: {schema}.{table}")
        ident = f"{_quote_ident(schema)}.{_quote_ident(table)}"
        total_rows = int(con.execute(f"SELECT count(*) FROM {ident}").fetchone()[0])
        cur = con.execute(f"SELECT * FROM {ident} LIMIT {capped}")
        columns = [desc[0] for desc in cur.description or ()]
        rows = [[_json_cell(v) for v in row] for row in cur.fetchall()]
    return {"schema": schema, "table": table, "columns": columns, "rows": rows, "total_rows": total_rows}


def run_readonly_query(db_path: Path, sql: str, limit: int = DEFAULT_QUERY_LIMIT) -> dict[str, Any]:
    """Execute one validated SELECT query against DuckDB read-only and return rows, columns, and timing."""
    cleaned = validate_readonly_sql(sql)
    capped = max(1, min(int(limit), MAX_QUERY_LIMIT))
    started = time.perf_counter()
    with _read_duckdb(db_path) as con:
        cur = con.execute(cleaned)
        columns = [desc[0] for desc in cur.description or ()]
        fetched = cur.fetchmany(capped + 1)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    truncated = len(fetched) > capped
    rows = [[_json_cell(v) for v in row] for row in fetched[:capped]]
    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
        "elapsed_ms": elapsed_ms,
    }


def rows_to_csv(columns: list[str], rows: list[list[Any]]) -> str:
    """Serialize tabular query results to RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if val is None else val for val in row])
    return buf.getvalue()


def build_dashboard_payload(db_path: Path, mlflow_path: Path, mlflow_url: str = DEFAULT_MLFLOW_URL) -> dict[str, Any]:
    """Build the complete JSON payload for all dashboard pages without holding any database lock."""
    with _read_duckdb(db_path) as con:
        runs = load_duckdb_runs(con)
    mlflow_data = load_mlflow_data(mlflow_path)
    primary = select_primary_runs(runs)
    primary_keys = {(r["schema"], r["run_id"]) for r in primary.values() if r is not None}

    slots_meta: list[dict[str, Any]] = []
    accuracy_matrix: dict[str, dict[str, float | None]] = {key: {} for key, _, _ in BENCHMARK_ROWS}
    breakdowns_by_slot: dict[str, dict[str, dict[str, Any]]] = {}

    for slot_key, family, stage, label in PRIMARY_SLOTS:
        run = primary[slot_key]
        test_entry = mlflow_data["test_set_slots"].get(slot_key)
        slots_meta.append(
            {
                "key": slot_key,
                "family": family,
                "stage": stage,
                "label": label,
                "run_id": run["run_id"] if run else None,
                "model": run["model"] if run else None,
                "superseded_fallback": bool(run["superseded"]) if run else False,
                "updated_at": run["updated_at"] if run else "",
                "test_run_name": test_entry["run_name"] if test_entry else None,
                "test_step": test_entry["step"] if test_entry else None,
            }
        )
        slot_bd: dict[str, dict[str, Any]] = {}
        for bench_key, _, _ in BENCHMARK_ROWS:
            if bench_key == "our_test_set":
                accuracy_matrix[bench_key][slot_key] = test_entry["passed_rate"] if test_entry else None
            elif bench_key in MACRO_KEYS:
                accuracy_matrix[bench_key][slot_key] = run["macro_rates"].get(bench_key) if run is not None else None
            elif run is not None and bench_key in run["breakdowns"] and bench_key not in run["superseded_benchmarks"]:
                bd = run["breakdowns"][bench_key]
                accuracy_matrix[bench_key][slot_key] = bd["pass_rate"]
                slot_bd[bench_key] = bd
            else:
                accuracy_matrix[bench_key][slot_key] = None
        breakdowns_by_slot[slot_key] = slot_bd

    older_runs: list[dict[str, Any]] = []
    for run in runs:
        if (run["schema"], run["run_id"]) in primary_keys:
            continue
        rates: dict[str, float | None] = {}
        for bench_key, _, _ in BENCHMARK_ROWS:
            if bench_key == "our_test_set":
                continue
            if bench_key in MACRO_KEYS:
                rates[bench_key] = run["macro_rates"].get(bench_key)
            elif bench_key in run["breakdowns"] and bench_key not in run["superseded_benchmarks"]:
                rates[bench_key] = run["breakdowns"][bench_key]["pass_rate"]
            else:
                rates[bench_key] = None
        if "mamo_complexlp" in run["breakdowns"]:
            rates["mamo_complexlp"] = run["breakdowns"]["mamo_complexlp"]["pass_rate"]
        older_runs.append(
            {
                "schema": run["schema"],
                "stage": run["stage"],
                "family": run["family"],
                "run_id": run["run_id"],
                "model": run["model"],
                "superseded": run["superseded"],
                "rates": rates,
            }
        )

    paired_diffs = {
        "gemma": compute_paired_diff(primary["gemma_base"], primary["gemma_sft"]),
        "nemotron": compute_paired_diff(primary["nemotron_base"], primary["nemotron_sft"]),
    }

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mlflow_url": mlflow_url,
        "benchmark_rows": [{"key": k, "label": lbl, "is_summary": summ} for k, lbl, summ in BENCHMARK_ROWS],
        "primary_slots": slots_meta,
        "accuracy_matrix": accuracy_matrix,
        "older_runs": older_runs,
        "breakdowns": breakdowns_by_slot,
        "paired_diffs": paired_diffs,
        "training": mlflow_data,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Formulation Eval Dashboard</title>
<style>
:root {
  --bg: #f4f6fa;
  --surface: #ffffff;
  --ink: #0f172a;
  --muted: #64748b;
  --border: #e2e8f0;
  --header: #0f172a;
  --accent: #2563eb;
  --gemma-base: #93c5fd;
  --gemma-sft: #1d4ed8;
  --nemo-base: #c4b5fd;
  --nemo-sft: #6d28d9;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: var(--bg);
  color: var(--ink);
  font-size: 14px;
  line-height: 1.45;
}
header {
  background: var(--header);
  color: #f8fafc;
  padding: 14px 24px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.brand { display: flex; align-items: baseline; gap: 12px; }
.brand h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
.stamp { color: #94a3b8; font-size: 12px; }
.actions { display: flex; gap: 8px; align-items: center; }
.btn {
  border: 1px solid #334155;
  background: #1e293b;
  color: #f8fafc;
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  text-decoration: none;
}
.btn:hover { background: #334155; }
.btn-primary { background: var(--accent); border-color: var(--accent); }
.btn-primary:hover { background: #1d4ed8; }
nav.tabs {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 0 24px;
  display: flex;
  gap: 6px;
  overflow-x: auto;
}
.tab {
  border: none;
  background: none;
  padding: 12px 16px;
  font-size: 14px;
  font-weight: 600;
  color: var(--muted);
  cursor: pointer;
  border-bottom: 2px solid transparent;
  white-space: nowrap;
}
.tab:hover { color: var(--ink); }
.tab.active { color: var(--accent); border-bottom-color: var(--accent); }
main { max-width: 1320px; margin: 20px auto; padding: 0 20px 40px; }
.page { display: none; }
.page.active { display: block; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
  margin-bottom: 18px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.card h2 { margin: 0; font-size: 16px; font-weight: 700; }
.card h3 { margin: 0 0 10px; font-size: 14px; font-weight: 700; }
.sub { color: var(--muted); font-size: 12px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: right; }
th:first-child, td:first-child { text-align: left; }
thead th {
  background: #f8fafc;
  color: #334155;
  font-weight: 600;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
tr.summary-row td { background: #f8fafc; font-weight: 700; border-top: 1px solid #cbd5e1; }
.pill {
  display: inline-block;
  min-width: 68px;
  text-align: center;
  padding: 4px 10px;
  border-radius: 6px;
  font-weight: 700;
  font-size: 13px;
}
.badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 6px;
  border-radius: 4px;
  background: #fef3c7;
  color: #92400e;
  margin-left: 4px;
}
.badge-ok { background: #dcfce7; color: #166534; }
.badge-run { background: #dbeafe; color: #1e40af; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
.pos { color: #15803d; font-weight: 700; }
.neg { color: #b91c1c; font-weight: 700; }
.zero { color: var(--muted); }
.toggle-row { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 10px; font-size: 12px; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }
.swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; }
.scroll-x { overflow-x: auto; }
.filter-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
select {
  padding: 6px 10px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  background: #fff;
  font-size: 13px;
}
.error-banner {
  background: #fef2f2;
  color: #991b1b;
  border: 1px solid #fecaca;
  border-radius: 8px;
  padding: 12px 16px;
  margin-bottom: 16px;
  display: none;
}
.explorer-layout { display: grid; grid-template-columns: 280px 1fr; gap: 18px; align-items: start; }
@media (max-width: 900px) { .explorer-layout { grid-template-columns: 1fr; } }
.schema-title {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 700;
  margin: 12px 0 4px;
}
.schema-title:first-child { margin-top: 0; }
.tbl-item {
  width: 100%;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  background: none;
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 6px 8px;
  font-size: 13px;
  color: var(--ink);
  cursor: pointer;
  text-align: left;
}
.tbl-item:hover { background: #f1f5f9; }
.tbl-item.active { background: #eff6ff; border-color: #bfdbfe; color: #1d4ed8; font-weight: 600; }
.tbl-cnt { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
textarea.sql-box {
  width: 100%;
  min-height: 110px;
  padding: 10px 12px;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px;
  line-height: 1.45;
  resize: vertical;
  background: #f8fafc;
  color: var(--ink);
}
.sql-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
.btn-light {
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: var(--ink);
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
}
.btn-light:hover { background: #f1f5f9; }
.cell-null { color: #94a3b8; font-style: italic; }
.cell-clip { max-width: 340px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.data-tbl td, .data-tbl th { text-align: left; font-size: 12px; padding: 6px 10px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Formulation Eval Dashboard</h1>
    <span class="stamp" id="stamp">Loading...</span>
  </div>
  <div class="actions">
    <button class="btn btn-primary" id="refreshBtn" type="button">Refresh</button>
    <a class="btn" id="mlflowLink" href="http://127.0.0.1:5000/#/experiments/1" target="_blank" rel="noopener">
      Open MLflow &nearr;
    </a>
  </div>
</header>
<nav class="tabs">
  <button class="tab active" data-page="page1" type="button">1. Accuracy Overview</button>
  <button class="tab" data-page="page2" type="button">2. Error Breakdown &amp; Rates</button>
  <button class="tab" data-page="page3" type="button">3. Base vs SFT Diff</button>
  <button class="tab" data-page="page4" type="button">4. Training &amp; Test Set</button>
  <button class="tab" data-page="page5" type="button">5. DuckDB Explorer</button>
</nav>
<main>
  <div class="error-banner" id="errorBanner"></div>

  <section id="page1" class="page active">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Accuracy Overview (%)</h2>
          <div class="sub">Latest active base and SFT runs across public MILP benchmarks and held-out test set</div>
        </div>
        <label class="toggle-row">
          <input type="checkbox" id="toggleOlder" />
          Show older / superseded runs
        </label>
      </div>
      <div class="scroll-x" id="accTableWrap"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <h2>Accuracy Comparison</h2>
        <div class="legend" id="barLegend"></div>
      </div>
      <div class="scroll-x" id="barChartWrap"></div>
    </div>
    <div class="card" id="olderCard" style="display:none;">
      <div class="card-head">
        <h2>Older / Superseded Runs (%)</h2>
        <div class="sub">Historical baselines and prior checkpoints</div>
      </div>
      <div class="scroll-x" id="olderTableWrap"></div>
    </div>
  </section>

  <section id="page2" class="page">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Error Breakdown &amp; Rates</h2>
          <div class="sub">
            Coverage = 1 &minus; format &minus; unverified | Execution = 1 &minus; crash |
            Precision = passed / executable
          </div>
        </div>
        <div class="filter-bar">
          <label for="slotFilter">Model:</label>
          <select id="slotFilter">
            <option value="all">All 4 Models</option>
          </select>
        </div>
      </div>
      <div class="scroll-x" id="breakdownWrap"></div>
    </div>
  </section>

  <section id="page3" class="page">
    <div class="grid-2" id="diffGrid"></div>
  </section>

  <section id="page4" class="page">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Hyperparameters &amp; Reproducibility</h2>
          <div class="sub">Logged MLflow params and repro.* provenance tags per training run</div>
        </div>
        <a class="btn btn-primary" id="mlflowLink2" href="http://127.0.0.1:5000/#/experiments/1"
           target="_blank" rel="noopener">View in MLflow &nearr;</a>
      </div>
      <div class="scroll-x" id="reproTableWrap"></div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <h2>Training Loss</h2>
          <div class="legend" id="trainLossLegend"></div>
        </div>
        <div id="trainLossSvg"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <h2>Eval Loss</h2>
          <div class="legend" id="evalLossLegend"></div>
        </div>
        <div id="evalLossSvg"></div>
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Held-Out SFT Test Set (MILP vs CP)</h2>
          <div class="sub">Read live from MLflow experiment formulation-sft</div>
        </div>
      </div>
      <div class="scroll-x" id="testTableWrap"></div>
    </div>
    <div class="card" id="familyCard" style="display:none;">
      <div class="card-head">
        <h2>Latest SFT Test-Set Pass Rate by Family (%)</h2>
      </div>
      <div class="scroll-x" id="familyTableWrap"></div>
    </div>
  </section>

  <section id="page5" class="page">
    <div class="explorer-layout">
      <div class="card">
        <div class="card-head">
          <h2>Schemas &amp; Tables</h2>
          <button class="btn-light" id="reloadTablesBtn" type="button">Reload</button>
        </div>
        <div id="duckdbTablesWrap"><div class="sub">Click tab to load schemas...</div></div>
      </div>
      <div>
        <div class="card">
          <div class="card-head">
            <div>
              <h2>Read-Only SQL Query (SELECT only)</h2>
              <div class="sub">Opens DuckDB with read_only=True per request (zero write locks)</div>
            </div>
          </div>
          <textarea id="sqlInput" class="sql-box" spellcheck="false">SELECT run_id, model, benchmark, result, count(*) AS n
FROM sft.milp
GROUP BY ALL
ORDER BY ALL
LIMIT 50</textarea>
          <div class="sql-controls">
            <button class="btn btn-primary" id="runSqlBtn" type="button">Run Query (Ctrl+Enter)</button>
            <button class="btn-light" id="dlJsonBtn" type="button">Download JSON</button>
            <button class="btn-light" id="dlCsvBtn" type="button">Download CSV</button>
            <span class="sub" id="sqlStatus"></span>
          </div>
          <div class="error-banner" id="sqlError" style="margin-top:10px;margin-bottom:0;"></div>
          <div class="scroll-x" id="sqlResultWrap" style="margin-top:12px;"></div>
        </div>
        <div class="card" id="previewCard" style="display:none;">
          <div class="card-head">
            <div>
              <h2 id="previewTitle">Table Preview</h2>
              <div class="sub" id="previewSub"></div>
            </div>
            <button class="btn-light" id="usePreviewSqlBtn" type="button">Load SELECT into editor</button>
          </div>
          <div class="scroll-x" id="previewWrap"></div>
        </div>
      </div>
    </div>
  </section>
</main>
<script>
const SLOT_COLORS = {
  gemma_base: "#93c5fd",
  gemma_sft: "#1d4ed8",
  nemotron_base: "#c4b5fd",
  nemotron_sft: "#6d28d9"
};
const LINE_COLORS = ["#1d4ed8", "#7c3aed", "#059669", "#d97706", "#dc2626", "#0891b2"];
let STATE = null;

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

function fmtPct(v) {
  return v === null || v === undefined ? "&mdash;" : (v * 100).toFixed(1) + "%";
}

function accPillStyle(v) {
  if (v === null || v === undefined) return "background:#f1f5f9;color:#94a3b8;";
  if (v >= 0.80) return "background:#dcfce7;color:#166534;";
  if (v >= 0.60) return "background:#ecfccb;color:#3f6212;";
  if (v >= 0.40) return "background:#fef9c3;color:#854d0e;";
  if (v >= 0.20) return "background:#ffedd5;color:#9a3412;";
  return "background:#fee2e2;color:#991b1b;";
}

function renderPage1(data) {
  const slots = data.primary_slots;
  let html = "<table><thead><tr><th>Benchmark</th>";
  for (const s of slots) {
    const tag = s.superseded_fallback ? '<span class="badge">legacy</span>' : "";
    const tip = s.run_id ? esc(s.run_id) : "no run";
    html += `<th title="${tip}">${esc(s.label)}${tag}</th>`;
  }
  html += "</tr></thead><tbody>";
  for (const row of data.benchmark_rows) {
    const cls = row.is_summary ? ' class="summary-row"' : "";
    html += `<tr${cls}><td>${esc(row.label)}</td>`;
    for (const s of slots) {
      const val = (data.accuracy_matrix[row.key] || {})[s.key];
      html += `<td><span class="pill" style="${accPillStyle(val)}">${fmtPct(val)}</span></td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table>";
  document.getElementById("accTableWrap").innerHTML = html;

  const leg = slots.map(s =>
    `<span class="legend-item"><span class="swatch" style="background:${SLOT_COLORS[s.key]}"></span>`
    + `${esc(s.label)}</span>`
  ).join("");
  document.getElementById("barLegend").innerHTML = leg;
  document.getElementById("barChartWrap").innerHTML = buildBarChartSvg(data);

  const olderCard = document.getElementById("olderCard");
  const showOlder = document.getElementById("toggleOlder").checked;
  olderCard.style.display = showOlder ? "block" : "none";
  if (showOlder) {
    const cols = ["industryor", "mamo_complex", "optmath_bench", "combined_3_hard", "macro_3_hard",
      "logior", "mamo_easylp", "nl4opt", "all", "macro_all", "mamo_complexlp"];
    const labels = {
      industryor: "IndustryOR", mamo_complex: "Mamo-210", optmath_bench: "OptMATH",
      combined_3_hard: "Combined (3 Hard)", macro_3_hard: "Macro (3 Hard)",
      logior: "LogiOR", mamo_easylp: "Mamo-Easy", nl4opt: "NL4Opt",
      all: "Combined (All)", macro_all: "Macro (All)", mamo_complexlp: "Mamo-197"
    };
    if (!data.older_runs.length) {
      document.getElementById("olderTableWrap").innerHTML = '<div class="sub">No older runs.</div>';
    } else {
      let oh = "<table><thead><tr><th>Run</th><th>Stage</th>";
      for (const c of cols) oh += `<th>${labels[c]}</th>`;
      oh += "</tr></thead><tbody>";
      for (const r of data.older_runs) {
        const badge = r.superseded ? '<span class="badge">superseded</span>' : "";
        oh += `<tr><td>${esc(r.run_id)}${badge}</td><td>${esc(r.family)} / ${esc(r.stage)}</td>`;
        for (const c of cols) oh += `<td>${fmtPct(r.rates[c])}</td>`;
        oh += "</tr>";
      }
      oh += "</tbody></table>";
      document.getElementById("olderTableWrap").innerHTML = oh;
    }
  }
}

function buildBarChartSvg(data) {
  const rows = data.benchmark_rows;
  const slots = data.primary_slots;
  const W = 1080, padL = 190, padR = 30, padT = 16, padB = 34;
  const groupH = 44, barH = 8, gap = 2;
  const H = padT + rows.length * groupH + padB;
  const plotW = W - padL - padR;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block;">`;
  for (let p = 0; p <= 100; p += 20) {
    const x = padL + (plotW * p) / 100;
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#64748b" font-size="11">${p}%</text>`;
  }
  rows.forEach((row, idx) => {
    const y0 = padT + idx * groupH;
    const fw = row.is_summary ? "700" : "500";
    svg += `<text x="${padL - 10}" y="${y0 + 22}" text-anchor="end" fill="#0f172a" `
      + `font-size="12" font-weight="${fw}">${esc(row.label)}</text>`;
    slots.forEach((s, si) => {
      const val = (data.accuracy_matrix[row.key] || {})[s.key];
      const y = y0 + 4 + si * (barH + gap);
      if (val === null || val === undefined) return;
      const bw = Math.max(2, plotW * val);
      svg += `<rect x="${padL}" y="${y}" width="${bw.toFixed(1)}" height="${barH}" rx="2" `
        + `fill="${SLOT_COLORS[s.key]}"><title>${esc(row.label)} | ${esc(s.label)}: `
        + `${(val * 100).toFixed(1)}%</title></rect>`;
    });
  });
  svg += "</svg>";
  return svg;
}

function renderPage2(data) {
  const sel = document.getElementById("slotFilter");
  const cur = sel.value;
  if (sel.options.length === 1) {
    for (const s of data.primary_slots) {
      const opt = document.createElement("option");
      opt.value = s.key;
      opt.textContent = s.label;
      sel.appendChild(opt);
    }
  }
  const chosen = cur === "all" ? data.primary_slots : data.primary_slots.filter(s => s.key === cur);
  const skipKeys = new Set(["our_test_set", "macro_3_hard", "macro_all"]);
  const benchRows = data.benchmark_rows.filter(r => !skipKeys.has(r.key));
  let html = "<table><thead><tr><th>Model</th><th>Benchmark</th><th>Pass</th><th>Coverage</th>"
    + "<th>Execution</th><th>Precision (Exec)</th><th>Crash</th><th>False Inf</th>"
    + "<th>Wrong Obj</th><th>Format Err</th><th>Unverified</th><th>P / F / U</th></tr></thead><tbody>";
  for (const s of chosen) {
    const bds = data.breakdowns[s.key] || {};
    for (const r of benchRows) {
      const m = bds[r.key];
      if (!m) continue;
      const cls = r.is_summary ? ' class="summary-row"' : "";
      html += `<tr${cls}><td>${esc(s.label)}</td><td>${esc(r.label)}</td>`
        + `<td><strong>${fmtPct(m.pass_rate)}</strong></td>`
        + `<td>${fmtPct(m.coverage_rate)}</td>`
        + `<td>${fmtPct(m.execution_rate)}</td>`
        + `<td>${fmtPct(m.precision_on_executable)}</td>`
        + `<td>${fmtPct(m.crash_rate)}</td>`
        + `<td>${fmtPct(m.false_infeasible_rate)}</td>`
        + `<td>${fmtPct(m.wrong_objective_rate)}</td>`
        + `<td>${fmtPct(m.format_error_rate)}</td>`
        + `<td>${fmtPct(m.unverified_rate)}</td>`
        + `<td>${m.passed} / ${m.failed} / ${m.unverified}</td></tr>`;
    }
  }
  html += "</tbody></table>";
  document.getElementById("breakdownWrap").innerHTML = html;
}

function fmtDelta(d) {
  if (d > 0) return `<span class="pos">+${d}</span>`;
  if (d < 0) return `<span class="neg">${d}</span>`;
  return '<span class="zero">0</span>';
}

function renderPage3(data) {
  const panels = [
    ["gemma", "Gemma Base vs Gemma SFT"],
    ["nemotron", "Nemotron Base vs Nemotron SFT"]
  ];
  let html = "";
  for (const [fam, title] of panels) {
    const diff = data.paired_diffs[fam];
    html += `<div class="card"><div class="card-head"><div><h2>${esc(title)}</h2>`
      + `<div class="sub">Base: ${esc(diff.base_run_id || "none")} &rarr; `
      + `SFT: ${esc(diff.sft_run_id || "none")}</div></div></div>`;
    if (!diff.rows.length) {
      html += '<div class="sub">No shared graded problems between base and SFT yet.</div></div>';
      continue;
    }
    html += '<div class="scroll-x"><table><thead><tr><th>Benchmark</th><th>N</th>'
      + '<th>Both Pass</th><th>SFT Gain</th><th>SFT Reg</th><th>Both Fail</th><th>Net &Delta;</th>'
      + '</tr></thead><tbody>';
    for (const r of diff.rows) {
      const badge = r.legacy ? '<span class="badge">legacy</span>' : "";
      html += `<tr><td>${esc(r.label)}${badge}</td><td>${r.n}</td><td>${r.both_pass}</td>`
        + `<td class="pos">+${r.sft_gain}</td><td class="neg">-${r.sft_regression}</td>`
        + `<td>${r.both_fail}</td><td>${fmtDelta(r.net_delta)}</td></tr>`;
    }
    for (const agg of [diff.combined_3_hard, diff.total]) {
      if (!agg) continue;
      html += `<tr class="summary-row"><td>${esc(agg.label)}</td><td>${agg.n}</td><td>${agg.both_pass}</td>`
        + `<td class="pos">+${agg.sft_gain}</td><td class="neg">-${agg.sft_regression}</td>`
        + `<td>${agg.both_fail}</td><td>${fmtDelta(agg.net_delta)}</td></tr>`;
    }
    html += "</tbody></table></div></div>";
  }
  document.getElementById("diffGrid").innerHTML = html;
}

function buildLineChartSvg(seriesList, field) {
  const active = seriesList.filter(s => (s[field] || []).length > 0);
  if (!active.length) {
    return { svg: '<div class="sub">No logged points in MLflow yet.</div>', legend: "" };
  }
  const W = 560, H = 240, padL = 50, padR = 16, padT = 14, padB = 30;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const s of active) {
    for (const pt of s[field]) {
      if (pt.step < minX) minX = pt.step;
      if (pt.step > maxX) maxX = pt.step;
      if (pt.value < minY) minY = pt.value;
      if (pt.value > maxY) maxY = pt.value;
    }
  }
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 0.1; maxY += 0.1; }
  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;">`;
  for (let i = 0; i <= 4; i++) {
    const v = minY + (i / 4) * (maxY - minY);
    const y = sy(v);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#64748b" `
      + `font-size="10">${v.toFixed(2)}</text>`;
  }
  svg += `<text x="${padL}" y="${H - 8}" fill="#64748b" font-size="10">step ${minX}</text>`;
  svg += `<text x="${W - padR}" y="${H - 8}" text-anchor="end" fill="#64748b" font-size="10">step ${maxX}</text>`;
  let legend = "";
  active.forEach((s, idx) => {
    const color = LINE_COLORS[idx % LINE_COLORS.length];
    const pts = s[field].map(p => `${sx(p.step).toFixed(1)},${sy(p.value).toFixed(1)}`).join(" ");
    svg += `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>`;
    legend += `<span class="legend-item"><span class="swatch" style="background:${color}"></span>`
      + `${esc(s.run_name)}</span>`;
  });
  svg += "</svg>";
  return { svg, legend };
}

function renderReproTable(data) {
  const metas = data.training.run_metadata || [];
  if (!metas.length) {
    document.getElementById("reproTableWrap").innerHTML = '<div class="sub">No training runs in MLflow.</div>';
    return;
  }
  let html = "<table><thead><tr><th>Run</th><th>Status</th><th>LR</th><th>Epochs</th>"
    + "<th>Eff. Batch</th><th>Weight Decay</th><th>Seed</th><th>Max Len</th>"
    + "<th>Dataset</th><th>HF Job ID</th><th>Git Commit</th><th>Checkpoint</th></tr></thead><tbody>";
  for (const m of metas) {
    const p = m.params || {};
    const r = m.repro || {};
    const statusCls = m.status === "FINISHED" ? "badge badge-ok" : "badge badge-run";
    const eff = m.effective_batch_size !== null && m.effective_batch_size !== undefined
      ? String(m.effective_batch_size) : "&mdash;";
    const tip = [
      p.model_name_or_path ? "model=" + p.model_name_or_path : "",
      r.config ? "config=" + r.config : "",
      p.lr_scheduler_type ? "sched=" + p.lr_scheduler_type : "",
      p.warmup_steps ? "warmup=" + p.warmup_steps : "",
      p.expert_parallel_size ? "ep=" + p.expert_parallel_size : "",
      p.use_peft ? "peft=" + p.use_peft : ""
    ].filter(Boolean).join(" | ");
    const ckpt = r.checkpoint_uri || r.checkpoint || "";
    const shortCkpt = ckpt.length > 32 ? "..." + ckpt.slice(-29) : ckpt;
    const commit = r.git_commit ? r.git_commit.slice(0, 8) : "";
    html += `<tr title="${esc(tip)}"><td><strong>${esc(m.run_name)}</strong></td>`
      + `<td><span class="${statusCls}">${esc(m.status)}</span></td>`
      + `<td>${esc(p.learning_rate || "") || "&mdash;"}</td>`
      + `<td>${esc(p.num_train_epochs || "") || "&mdash;"}</td>`
      + `<td>${eff}</td>`
      + `<td>${esc(p.weight_decay || "") || "&mdash;"}</td>`
      + `<td>${esc(p.seed || "") || "&mdash;"}</td>`
      + `<td>${esc(p.max_length || "") || "&mdash;"}</td>`
      + `<td>${esc(r.dataset || "") || "&mdash;"}</td>`
      + `<td class="mono">${esc(r.hf_job_id || "") || "&mdash;"}</td>`
      + `<td class="mono" title="${esc(r.git_commit || "")}">${esc(commit) || "&mdash;"}</td>`
      + `<td class="mono" title="${esc(ckpt)}">${esc(shortCkpt) || "&mdash;"}</td></tr>`;
  }
  html += "</tbody></table>";
  document.getElementById("reproTableWrap").innerHTML = html;
}

function renderPage4(data) {
  renderReproTable(data);
  const curves = data.training.loss_curves || [];
  const tr = buildLineChartSvg(curves, "train_loss");
  document.getElementById("trainLossSvg").innerHTML = tr.svg;
  document.getElementById("trainLossLegend").innerHTML = tr.legend;
  const ev = buildLineChartSvg(curves, "eval_loss");
  document.getElementById("evalLossSvg").innerHTML = ev.svg;
  document.getElementById("evalLossLegend").innerHTML = ev.legend;

  const runs = data.training.test_runs || [];
  if (!runs.length) {
    document.getElementById("testTableWrap").innerHTML = '<div class="sub">No test-set runs in MLflow.</div>';
    document.getElementById("familyCard").style.display = "none";
    return;
  }
  let html = "<table><thead><tr><th>Run</th><th>Step</th><th>Passed</th><th>Strict Pass</th>"
    + "<th>Pass w/ Values</th><th>MILP Pass</th><th>CP Pass</th><th>Ran</th><th>Tags</th>"
    + "<th>Mean Tokens</th></tr></thead><tbody>";
  for (const r of runs) {
    const cnt = r.num_passed !== null && r.num_rows !== null
      ? `${Math.round(r.num_passed)} / ${Math.round(r.num_rows)}` : "&mdash;";
    const toks = r.mean_completion_tokens !== null ? Math.round(r.mean_completion_tokens) : "&mdash;";
    html += `<tr><td>${esc(r.run_name)}</td><td>${r.step}</td><td>${cnt}</td>`
      + `<td><strong>${fmtPct(r.passed_rate)}</strong></td>`
      + `<td>${fmtPct(r.passed_with_values_rate)}</td>`
      + `<td>${fmtPct(r.milp_pass_rate)}</td>`
      + `<td>${fmtPct(r.cp_pass_rate)}</td>`
      + `<td>${fmtPct(r.ran_rate)}</td>`
      + `<td>${fmtPct(r.has_tags_rate)}</td>`
      + `<td>${toks}</td></tr>`;
  }
  html += "</tbody></table>";
  document.getElementById("testTableWrap").innerHTML = html;

  const sftSlots = ["gemma_sft", "nemotron_sft"]
    .map(k => ({ key: k, entry: data.training.test_set_slots[k] }))
    .filter(x => x.entry && Object.keys(x.entry.families || {}).length);
  if (!sftSlots.length) {
    document.getElementById("familyCard").style.display = "none";
    return;
  }
  document.getElementById("familyCard").style.display = "block";
  const fams = [...new Set(sftSlots.flatMap(x => Object.keys(x.entry.families)))].sort();
  let fh = "<table><thead><tr><th>Family</th>";
  for (const x of sftSlots) fh += `<th>${esc(x.entry.run_name)} (step ${x.entry.step})</th>`;
  fh += "</tr></thead><tbody>";
  for (const f of fams) {
    fh += `<tr><td>${esc(f)}</td>`;
    for (const x of sftSlots) {
      const v = x.entry.families[f];
      fh += `<td><span class="pill" style="${accPillStyle(v)}">${fmtPct(v)}</span></td>`;
    }
    fh += "</tr>";
  }
  fh += "</tbody></table>";
  document.getElementById("familyTableWrap").innerHTML = fh;
}

function renderAll(data) {
  STATE = data;
  document.getElementById("stamp").textContent = "Updated " + data.generated_at;
  document.getElementById("mlflowLink").href = data.mlflow_url;
  document.getElementById("mlflowLink2").href = data.mlflow_url;
  renderPage1(data);
  renderPage2(data);
  renderPage3(data);
  renderPage4(data);
}

async function loadData() {
  const banner = document.getElementById("errorBanner");
  banner.style.display = "none";
  try {
    const res = await fetch("/api/data", { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    renderAll(await res.json());
  } catch (err) {
    banner.textContent = "Failed to load dashboard data: " + err.message;
    banner.style.display = "block";
  }
}

let DUCKDB_LOADED = false;
let ACTIVE_TABLE = null;

function renderDataTable(columns, rows) {
  if (!columns || !columns.length) return '<div class="sub">Query returned no columns.</div>';
  let html = '<table class="data-tbl"><thead><tr>';
  for (const c of columns) html += `<th>${esc(c)}</th>`;
  html += "</tr></thead><tbody>";
  if (!rows.length) {
    html += `<tr><td colspan="${columns.length}" class="sub">0 rows</td></tr>`;
  } else {
    for (const row of rows) {
      html += "<tr>";
      for (const val of row) {
        if (val === null || val === undefined) {
          html += '<td class="cell-null">NULL</td>';
        } else {
          const text = String(val);
          html += `<td class="cell-clip" title="${esc(text)}">${esc(text)}</td>`;
        }
      }
      html += "</tr>";
    }
  }
  html += "</tbody></table>";
  return html;
}

async function loadDuckdbTables() {
  const wrap = document.getElementById("duckdbTablesWrap");
  wrap.innerHTML = '<div class="sub">Loading tables...</div>';
  try {
    const res = await fetch("/api/duckdb/tables", { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    DUCKDB_LOADED = true;
    if (!data.schemas.length) {
      wrap.innerHTML = '<div class="sub">No tables found.</div>';
      return;
    }
    let html = "";
    for (const s of data.schemas) {
      html += `<div class="schema-title">${esc(s.schema)}</div>`;
      for (const t of s.tables) {
        const key = `${t.schema}.${t.name}`;
        const active = ACTIVE_TABLE === key ? " active" : "";
        html += `<button class="tbl-item${active}" data-schema="${esc(t.schema)}" data-table="${esc(t.name)}" `
          + `type="button"><span>${esc(t.name)}</span><span class="tbl-cnt">${t.row_count.toLocaleString()}</span>`
          + "</button>";
      }
    }
    wrap.innerHTML = html;
    wrap.querySelectorAll(".tbl-item").forEach(btn => {
      btn.addEventListener("click", () => selectDuckdbTable(btn.dataset.schema, btn.dataset.table));
    });
  } catch (err) {
    wrap.innerHTML = `<div class="sub neg">Error: ${esc(err.message)}</div>`;
  }
}

async function selectDuckdbTable(schema, table) {
  ACTIVE_TABLE = `${schema}.${table}`;
  document.querySelectorAll(".tbl-item").forEach(b => {
    b.classList.toggle("active", `${b.dataset.schema}.${b.dataset.table}` === ACTIVE_TABLE);
  });
  const card = document.getElementById("previewCard");
  card.style.display = "block";
  document.getElementById("previewTitle").textContent = `${schema}.${table}`;
  document.getElementById("previewSub").textContent = "Loading sample rows...";
  document.getElementById("previewWrap").innerHTML = "";
  try {
    const q = new URLSearchParams({ schema, table, limit: "25" });
    const res = await fetch("/api/duckdb/preview?" + q.toString(), { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    document.getElementById("previewSub").textContent =
      `Showing ${data.rows.length} of ${data.total_rows.toLocaleString()} rows (${data.columns.length} columns)`;
    document.getElementById("previewWrap").innerHTML = renderDataTable(data.columns, data.rows);
  } catch (err) {
    document.getElementById("previewSub").textContent = "Error: " + err.message;
  }
}

async function runDuckdbQuery() {
  const sql = document.getElementById("sqlInput").value;
  const errBox = document.getElementById("sqlError");
  const status = document.getElementById("sqlStatus");
  errBox.style.display = "none";
  status.textContent = "Running...";
  try {
    const res = await fetch("/api/duckdb/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql, limit: 500 })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    const trunc = data.truncated ? " (truncated at 500)" : "";
    status.textContent = `${data.row_count} rows in ${data.elapsed_ms} ms${trunc}`;
    document.getElementById("sqlResultWrap").innerHTML = renderDataTable(data.columns, data.rows);
  } catch (err) {
    status.textContent = "";
    errBox.textContent = err.message;
    errBox.style.display = "block";
  }
}

function downloadDuckdb(format) {
  const sql = document.getElementById("sqlInput").value;
  const q = new URLSearchParams({ sql, format, limit: "5000", download: "1" });
  window.location.href = "/api/duckdb/query?" + q.toString();
}

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.page).classList.add("active");
    if (btn.dataset.page === "page5" && !DUCKDB_LOADED) loadDuckdbTables();
  });
});
document.getElementById("refreshBtn").addEventListener("click", () => {
  loadData();
  if (DUCKDB_LOADED) loadDuckdbTables();
});
document.getElementById("toggleOlder").addEventListener("change", () => STATE && renderPage1(STATE));
document.getElementById("slotFilter").addEventListener("change", () => STATE && renderPage2(STATE));
document.getElementById("reloadTablesBtn").addEventListener("click", loadDuckdbTables);
document.getElementById("runSqlBtn").addEventListener("click", runDuckdbQuery);
document.getElementById("dlJsonBtn").addEventListener("click", () => downloadDuckdb("json"));
document.getElementById("dlCsvBtn").addEventListener("click", () => downloadDuckdb("csv"));
document.getElementById("usePreviewSqlBtn").addEventListener("click", () => {
  if (!ACTIVE_TABLE) return;
  document.getElementById("sqlInput").value = `SELECT * FROM ${ACTIVE_TABLE} LIMIT 50`;
  runDuckdbQuery();
});
document.getElementById("sqlInput").addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runDuckdbQuery();
  }
});
loadData();
</script>
</body>
</html>
"""


class DashboardServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the read-only DuckDB and MLflow paths."""

    def __init__(self, address: tuple[str, int], db_path: Path, mlflow_path: Path, mlflow_url: str) -> None:
        self.db_path = db_path
        self.mlflow_path = mlflow_path
        self.mlflow_url = mlflow_url
        super().__init__(address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    """Serve the 5-page HTML dashboard, /api/data JSON, and read-only /api/duckdb/* endpoints."""

    server: DashboardServer

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for header, value in (extra_headers or {}).items():
            self.send_header(header, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any, download_name: str | None = None) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Disposition": f'attachment; filename="{download_name}"'} if download_name else None
        self._send_bytes(status, "application/json; charset=utf-8", body, headers)

    def _handle_query(self, sql: str, limit: int, fmt: str, download: bool) -> None:
        try:
            result = run_readonly_query(self.server.db_path, sql, limit=limit)
        except (ValueError, duckdb.Error) as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        if fmt == "csv":
            csv_text = rows_to_csv(result["columns"], result["rows"]).encode("utf-8")
            headers = {"Content-Disposition": 'attachment; filename="query_results.csv"'} if download else None
            self._send_bytes(HTTPStatus.OK, "text/csv; charset=utf-8", csv_text, headers)
            return
        self._send_json(HTTPStatus.OK, result, download_name="query_results.json" if download else None)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
            return
        if path == "/health":
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", b'{"status":"ok"}')
            return
        if path == "/api/data":
            try:
                payload = build_dashboard_payload(self.server.db_path, self.server.mlflow_path, self.server.mlflow_url)
                self._send_json(HTTPStatus.OK, payload)
            except Exception as error:
                logger.exception("dashboard payload failed")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
            return
        if path == "/api/duckdb/tables":
            try:
                self._send_json(HTTPStatus.OK, list_duckdb_tables(self.server.db_path))
            except Exception as error:
                logger.exception("duckdb table list failed")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
            return
        if path == "/api/duckdb/preview":
            schema = params.get("schema", [""])[0]
            table = params.get("table", [""])[0]
            try:
                limit = int(params.get("limit", [str(DEFAULT_PREVIEW_LIMIT)])[0])
                self._send_json(HTTPStatus.OK, preview_duckdb_table(self.server.db_path, schema, table, limit=limit))
            except (ValueError, duckdb.Error) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        if path == "/api/duckdb/query":
            sql = params.get("sql", [""])[0]
            fmt = params.get("format", ["json"])[0].lower()
            download = params.get("download", ["0"])[0] in ("1", "true", "yes")
            try:
                limit = int(params.get("limit", [str(DEFAULT_QUERY_LIMIT)])[0])
            except ValueError as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            self._handle_query(sql, limit, fmt, download)
            return
        self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path != "/api/duckdb/query":
            self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            sql = str(body.get("sql", ""))
            limit = int(body.get("limit", DEFAULT_QUERY_LIMIT))
            fmt = str(body.get("format", "json")).lower()
            download = bool(body.get("download", False))
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        self._handle_query(sql, limit, fmt, download)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(format, *args)


def create_server(
    host: str, port: int, db_path: Path, mlflow_path: Path, mlflow_url: str = DEFAULT_MLFLOW_URL
) -> DashboardServer:
    """Create a configured DashboardServer without starting the serve loop."""
    return DashboardServer((host, port), db_path, mlflow_path, mlflow_url)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--db", type=Path, default=database_path())
    parser.add_argument("--mlflow", type=Path, default=data_root() / "mlflow" / "mlflow.db")
    parser.add_argument("--mlflow-url", default=DEFAULT_MLFLOW_URL)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    server = create_server(args.host, args.port, args.db, args.mlflow, args.mlflow_url)
    logger.info("Formulation eval dashboard serving at http://%s:%d/", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
