"""Export DCP-Bench prompts and grade completions with its official evaluator.

Run: python -m src.eval.dcp_bench export --out <prompts.jsonl>
     python -m src.eval.dcp_bench score --checkout <dir> --prompts <jsonl> --answers <jsonl> --out <results.jsonl>
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.formulate.response_format import extract_code
from src.eval.sources import fetch, load_sources

SOURCE = "dcp_bench_open"
SYSTEM = (
    "Write one Python file using CPMpy. Define build(instance) returning (model, outputs), "
    "where outputs is a dictionary of exactly the requested names mapped to integer or boolean "
    "expressions or arrays. Read input values from the instance dict. The grader solves the model. "
    "Do not solve, print, or read files. Set the objective on the model if the problem requires one. "
    "Return <PARADIGM>CP</PARADIGM><MODEL>Python source</MODEL>."
)


def build_prompts(out: Path) -> None:
    source = load_sources("eval")[SOURCE]
    with fetch(SOURCE, source).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != source["rows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected DCP-Bench release contents")
    with out.open("x", encoding="utf-8") as stream:
        for row in rows:
            names = json.dumps(row["decision_variables"])
            user = f"{row['description']}\n\nRequired output names: {names}."
            if row["example_instance"]:
                user += f"\nExample input: {row['example_instance']}"
            prompt = {
                "id": row["id"],
                "set": SOURCE,
                "paradigm": "cp",
                "sample_id": f"benchmark/{SOURCE}/{row['id']}",
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            }
            stream.write(json.dumps(prompt) + "\n")


def grade(prompts: Path, answers: Path, out: Path, checkout: Path) -> None:
    if shutil.which("docker") is None:
        raise RuntimeError("The official DCP-Bench grader needs a running Docker Linux engine")
    if not (checkout / "evaluation" / "check.py").is_file():
        raise ValueError("Point --checkout at the DCP-Bench-Open v0.3.0 checkout with its grader installed")
    subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True, capture_output=True)
    with prompts.open(encoding="utf-8") as stream:
        questions = {row["id"]: row for row in map(json.loads, stream)}
    seen = set()
    with answers.open(encoding="utf-8") as stream, out.open("x", encoding="utf-8") as results:
        for row in map(json.loads, stream):
            key = row["id"]
            if key in seen or key not in questions or row.get("sample_id") != questions[key]["sample_id"]:
                raise ValueError(f"Unexpected or repeated DCP-Bench answer ID: {key}")
            seen.add(key)
            code = extract_code(row["text"], "cp")
            if code is None:
                verdict = {"accepted": False, "reason": "invalid_format"}
            else:
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "candidate.py"
                    path.write_text(code, encoding="utf-8")
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "evaluation.check",
                            str(path),
                            "--problem",
                            key,
                            "--solver",
                            "cpmpy_python",
                            "--instance-count",
                            "1000000",
                        ],
                        cwd=checkout,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                if result.returncode not in (0, 1) or not result.stdout.strip():
                    raise RuntimeError(f"DCP-Bench evaluator stopped for {key}: {result.stderr.strip()}")
                verdict = json.loads(result.stdout)
            results.write(json.dumps({"id": key, "verdict": verdict}) + "\n")
            results.flush()
        for key in questions.keys() - seen:
            results.write(json.dumps({"id": key, "verdict": {"accepted": None, "reason": "no_answer"}}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--out", type=Path, required=True)
    score = sub.add_parser("score")
    score.add_argument("--checkout", type=Path, required=True)
    score.add_argument("--prompts", type=Path, required=True)
    score.add_argument("--answers", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        build_prompts(args.out)
    else:
        grade(args.prompts, args.answers, args.out, args.checkout)


if __name__ == "__main__":
    main()
