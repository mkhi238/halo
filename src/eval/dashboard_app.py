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
    ("combined_3_hard", "3 Hard Benchmarks — Weighted Avg", True),
    ("macro_3_hard", "3 Hard Benchmarks — Unweighted Avg", True),
    ("logior", "LogiOR", False),
    ("mamo_easylp", "Mamo-Easy", False),
    ("nl4opt", "NL4Opt", False),
    ("all", "All 6 Benchmarks — Weighted Avg", True),
    ("macro_all", "All 6 Benchmarks — Unweighted Avg", True),
    ("our_test_set", "Our Test Set", True),
)
MACRO_KEYS = frozenset({"macro_3_hard", "macro_all"})
BENCHMARK_LABELS = {key: label for key, label, _ in BENCHMARK_ROWS}
BENCHMARK_LABELS["mamo_complexlp"] = "Mamo-Complex (197)"
PUBLIC_BENCHMARK_KEYS = ("industryor", "mamo_complex", "optmath_bench", "logior", "mamo_easylp", "nl4opt")
PRIMARY_SLOTS = (
    ("gemma_base", "gemma", "base", "Gemma Base"),
    ("gemma_sft", "gemma", "sft", "Gemma SFT"),
    ("gemma_grpo", "gemma", "grpo", "Gemma GRPO"),
    ("nemotron_base", "nemotron", "base", "Nemotron Base"),
    ("nemotron_sft", "nemotron", "sft", "Nemotron SFT"),
    ("nemotron_grpo", "nemotron", "grpo", "Nemotron GRPO"),
)
TRACEBACK_ERROR_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception):")
VERSION_TAG_RE = re.compile(r"(?:^|[-_])([rv])(\d+)(?:$|[-_])", re.IGNORECASE)
TRAIN_LOSS_KEYS = ("train/loss", "loss", "train_loss")
EVAL_LOSS_KEYS = ("eval/loss", "eval_loss")
TEST_METRICS = {
    field: f"test/paradigm/{field}" if field in ("milp_pass_rate", "cp_pass_rate") else f"test/{field}"
    for field in (
        "passed_rate",
        "passed_with_values_rate",
        "num_passed",
        "num_rows",
        "milp_pass_rate",
        "cp_pass_rate",
        "ran_rate",
        "optimal_status_rate",
        "has_tags_rate",
        "has_headings_rate",
        "mean_completion_tokens",
    )
}
LEADING_SQL_COMMENT_RE = re.compile(r"^(?:\s*(?:--[^\n]*(?:\n|$)|/\*[\s\S]*?\*/))+")
FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|"
    r"PRAGMA|CALL|SET|TRUNCATE|MERGE|VACUUM|CHECKPOINT|EXECUTE|PREPARE)\b",
    re.IGNORECASE,
)
DEFAULT_PREVIEW_LIMIT = 25
DEFAULT_QUERY_LIMIT = 500
MAX_QUERY_LIMIT = 10000
HTML_PAGE = (Path(__file__).parent / "dashboard_app.html").read_bytes()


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
        exists = con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE schema_name = ? AND table_name = 'milp'", [schema]
        ).fetchone()[0]
        if not exists:
            continue
        query = (
            "SELECT run_id, model, benchmark, problem_id, result, reason, CAST(updated_at AS VARCHAR)"
            f" FROM {schema}.milp"
        )
        for run_id, model, benchmark, problem_id, result, reason, updated_at in con.execute(query).fetchall():
            try:
                family = model_family(model)
            except ValueError:
                continue
            run_stage = "grpo" if schema == "sft" and "grpo" in run_id.lower() else stage
            entry = runs.setdefault(
                (schema, run_id),
                {
                    "schema": schema,
                    "stage": run_stage,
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
    """Pick the single best run for each of the 6 model slots, preferring non-superseded and newer versions."""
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


def _loss_curve(latest_by_key_step: dict[str, dict[int, float]], keys: tuple[str, ...]) -> list[dict] | None:
    key = next((k for k in keys if k in latest_by_key_step), None)
    if key is None:
        return None
    return [{"step": s, "value": v} for s, v in sorted(latest_by_key_step[key].items())]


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

            train_loss = _loss_curve(latest_by_key_step, TRAIN_LOSS_KEYS)
            eval_loss = _loss_curve(latest_by_key_step, EVAL_LOSS_KEYS)
            if train_loss is not None or eval_loss is not None:
                loss_curves.append(
                    {
                        "run_name": name,
                        "run_uuid": uuid,
                        "family": family,
                        "status": status,
                        "train_loss": train_loss or [],
                        "eval_loss": eval_loss or [],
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
                    **{field: latest_by_key_step.get(key, {}).get(step) for field, key in TEST_METRICS.items()},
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
                    stage = "grpo" if "grpo" in name.lower() else "sft"
                    slot = f"{family}_{stage}"
                    ver, prefer_v = _version_rank(name, stage)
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


def _current_breakdown(run: dict[str, Any], key: str) -> bool:
    return key not in MACRO_KEYS and key in run["breakdowns"] and key not in run["superseded_benchmarks"]


def _benchmark_rate(run: dict[str, Any], key: str) -> float | None:
    if key in MACRO_KEYS:
        return run["macro_rates"].get(key)
    return run["breakdowns"][key]["pass_rate"] if _current_breakdown(run, key) else None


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
        for bench_key, _, _ in BENCHMARK_ROWS:
            if bench_key == "our_test_set":
                accuracy_matrix[bench_key][slot_key] = test_entry["passed_rate"] if test_entry else None
            else:
                accuracy_matrix[bench_key][slot_key] = _benchmark_rate(run, bench_key) if run is not None else None
        breakdowns_by_slot[slot_key] = (
            {key: run["breakdowns"][key] for key, _, _ in BENCHMARK_ROWS if _current_breakdown(run, key)}
            if run is not None
            else {}
        )

    older_runs: list[dict[str, Any]] = []
    for run in runs:
        if (run["schema"], run["run_id"]) in primary_keys:
            continue
        rates = {key: _benchmark_rate(run, key) for key, _, _ in BENCHMARK_ROWS if key != "our_test_set"}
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
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE)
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
