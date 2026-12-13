"""Check the user prompts of an SFT export, as the model sees them, against benchmark descriptions.

Run: python -m src.eval.export_overlap <export_dir> (--benchmarks <jsonl>... | --db <duckdb>) --out <report.json>
"""

import argparse
import json
import logging
from pathlib import Path

import duckdb

from src.eval.benchmark_overlap import DescriptionIndex

logger = logging.getLogger(__name__)

SPLITS = ("train_sft", "eval_sft", "test_sft", "grpo", "heldout")
TOP_ROWS = 3


def load_benchmark_file(index: DescriptionIndex, path: Path) -> int:
    """Add every description of a benchmark JSONL (problem_id, description); returns the row count."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        index.add(row["description"], row["problem_id"])
    return len(rows)


def load_benchmark_tables(index: DescriptionIndex, con: duckdb.DuckDBPyConnection) -> int:
    """Add every description of the eval schema's tables; returns the row count."""
    tables = [
        t for (t,) in con.execute("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'eval'").fetchall()
    ]
    if not tables:
        raise ValueError("the database holds no eval tables")
    count = 0
    for table in tables:
        identifier = '"' + table.replace('"', '""') + '"'
        for problem_id, description in con.execute(
            f"SELECT problem_id, description FROM eval.{identifier}"
        ).fetchall():
            index.add(description, problem_id)
            count += 1
    return count


def audit_split(index: DescriptionIndex, rows: list[dict]) -> dict:
    """Exact or Jaccard matches of each row's user prompt, and the rows sharing the most benchmark 5-grams."""
    matches, closest = [], []
    for row in rows:
        (text,) = [m["content"] for m in row["prompt"] if m["role"] == "user"]
        found = index.find(text)
        if found:
            matches.append({"sample_id": row["sample_id"], "benchmarks": sorted(found)})
        share, benchmark_id = index.largest_containment(text)
        closest.append({"share": round(share, 4), "sample_id": row["sample_id"], "benchmark": benchmark_id})
    closest.sort(key=lambda r: r["share"], reverse=True)
    return {"rows": len(rows), "matches": matches, "closest": closest[:TOP_ROWS]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--benchmarks", type=Path, action="append", default=[], help="benchmark JSONL; repeatable")
    parser.add_argument("--db", type=Path, help="DuckDB file whose eval tables are also checked, opened read-only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.benchmarks and not args.db:
        parser.error("give --benchmarks or --db")

    index = DescriptionIndex()
    sources = {str(path): load_benchmark_file(index, path) for path in args.benchmarks}
    if args.db:
        with duckdb.connect(str(args.db), read_only=True) as con:
            sources[f"{args.db}:eval"] = load_benchmark_tables(index, con)
    report = {"benchmark_rows": sources, "splits": {}}
    for split in SPLITS:
        lines = (args.export_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        result = audit_split(index, [json.loads(line) for line in lines if line.strip()])
        report["splits"][split] = result
        top = result["closest"][0] if result["closest"] else {}
        logger.info("%s: %d rows, %d matches, closest %s", split, result["rows"], len(result["matches"]), top)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
