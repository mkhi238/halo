"""One-time migration of the milp, cp and maxsat schemas into problem_frameworks and problem_samples."""

import argparse
import json
import logging
from pathlib import Path

import duckdb

from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.paradigms import PARADIGMS
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples

logger = logging.getLogger(__name__)


def _problem_signature(con: duckdb.DuckDBPyConnection, schema: str, problem_id: str) -> tuple:
    problem = con.execute(
        f"SELECT family, objective, constraints::VARCHAR FROM {schema}.problems WHERE problem_id = ?", [problem_id]
    ).fetchone()
    instances = con.execute(
        f"SELECT data::VARCHAR, status, true_optimum FROM {schema}.instances WHERE problem_id = ? ORDER BY instance_id",
        [problem_id],
    ).fetchall()
    return (problem, tuple(instances))


def _move_problems(con: duckdb.DuckDBPyConnection, paradigm: str, renames: dict[tuple[str, str], str]) -> None:
    for (problem_id,) in con.execute(f"SELECT problem_id FROM {paradigm}.problems ORDER BY problem_id").fetchall():
        target_id = problem_id
        exists = con.execute(
            "SELECT count(*) FROM problem_frameworks.problems WHERE problem_id = ?", [problem_id]
        ).fetchone()[0]
        if exists:
            held = _problem_signature(con, "problem_frameworks", problem_id)
            if held == _problem_signature(con, paradigm, problem_id):
                continue
            target_id = f"{problem_id}-{paradigm}"
            renames[(paradigm, problem_id)] = target_id
        family, objective, constraints, source, split = con.execute(
            f"SELECT family, objective, constraints::VARCHAR, source, split FROM {paradigm}.problems WHERE problem_id = ?",
            [problem_id],
        ).fetchone()
        con.execute(
            "INSERT INTO problem_frameworks.problems VALUES (?, ?, ?, ?, ?, ?, ?)",
            [target_id, FAMILIES[family].family_id, family, objective, constraints, source, split],
        )
        con.execute(
            "INSERT INTO problem_frameworks.instances"
            f" SELECT replace(instance_id, ?, ?), ?, data, status, true_optimum, reference_solution"
            f" FROM {paradigm}.instances WHERE problem_id = ?",
            [problem_id, target_id, target_id, problem_id],
        )


def _move_samples(con: duckdb.DuckDBPyConnection, paradigm: str, renames: dict[tuple[str, str], str]) -> None:
    variant_map: dict[tuple[str, int], int] = {}
    rows = con.execute(
        f"SELECT problem_id, variant, setting, style, model, text, tokens_in, tokens_out, cost_usd"
        f" FROM {paradigm}.descriptions ORDER BY problem_id, variant"
    ).fetchall()
    for problem_id, variant, setting, style, model, text, tokens_in, tokens_out, cost in rows:
        target_id = renames.get((paradigm, problem_id), problem_id)
        held = con.execute(
            "SELECT text FROM problem_samples.descriptions WHERE problem_id = ? AND variant = ?", [target_id, variant]
        ).fetchone()
        new_variant = variant
        if held is not None and held[0] == text:
            variant_map[(problem_id, variant)] = variant
            continue
        if held is not None:
            new_variant = con.execute(
                "SELECT max(variant) + 1 FROM problem_samples.descriptions WHERE problem_id = ?", [target_id]
            ).fetchone()[0]
        variant_map[(problem_id, variant)] = new_variant
        con.execute(
            "INSERT INTO problem_samples.descriptions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [target_id, new_variant, setting, style, model, text, tokens_in, tokens_out, cost],
        )
    candidates = con.execute(
        f"SELECT candidate_id, problem_id, variant, attempt, model, code, outcome, failure_reason, tokens_in,"
        f" tokens_out, cost_usd FROM {paradigm}.candidates ORDER BY candidate_id"
    ).fetchall()
    for (
        candidate_id,
        problem_id,
        variant,
        attempt,
        model,
        code,
        outcome,
        reason,
        tokens_in,
        tokens_out,
        cost,
    ) in candidates:
        target_id = renames.get((paradigm, problem_id), problem_id)
        con.execute(
            "INSERT INTO problem_samples.candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                f"{paradigm}/{candidate_id}",
                target_id,
                variant_map[(problem_id, variant)],
                paradigm,
                attempt,
                model,
                code,
                outcome,
                reason,
                tokens_in,
                tokens_out,
                cost,
            ],
        )


def migrate(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Copy every paradigm's rows into the shared tables; the old schemas are left in place."""
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    renames: dict[tuple[str, str], str] = {}
    con.begin()
    try:
        present = [
            p
            for p in PARADIGMS
            if con.execute("SELECT count(*) FROM information_schema.schemata WHERE schema_name = ?", [p]).fetchone()[0]
        ]
        for paradigm in present:
            _move_problems(con, paradigm, renames)
        for paradigm in present:
            _move_samples(con, paradigm, renames)
        con.commit()
    except Exception:
        con.rollback()
        raise
    counts = {
        f"{schema}.{table}": con.execute(f"SELECT count(*) FROM {schema}.{table}").fetchone()[0]
        for schema, table in (
            ("problem_frameworks", "problems"),
            ("problem_frameworks", "instances"),
            ("problem_samples", "descriptions"),
            ("problem_samples", "candidates"),
        )
    }
    counts["renamed_problems"] = len(renames)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with duckdb.connect(str(args.db)) as con:
        logger.info("%s", json.dumps(migrate(con)))


if __name__ == "__main__":
    main()
