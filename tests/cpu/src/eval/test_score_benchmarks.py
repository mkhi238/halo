import argparse
import json
from functools import partial

import duckdb
import httpx
import pytest

from src.data.formulate.score_candidate import CandidateRun, run_candidate
from src.eval import score_benchmarks
from src.eval.score_benchmarks import export_eval, matches_answer, request_answer, run_eval, run_model, score_answer

GOOD = "<PARADIGM>milp</PARADIGM><MODEL>def solve(data):\n    return {'status': 'optimal', 'objective': 42.0, 'solution': {}}</MODEL>"
WRONG = "<PARADIGM>milp</PARADIGM><MODEL>def solve(data):\n    return {'status': 'optimal', 'objective': 41.0, 'solution': {}}</MODEL>"
CRASH = "<PARADIGM>milp</PARADIGM><MODEL>def solve(data):\n    raise ValueError('boom')</MODEL>"


def test_score_answer_pass_fail_and_malformed():
    assert score_answer(GOOD, "q", 42.0)[0] == "passed"
    outcome, reason, code = score_answer(WRONG, "q", 42.0)
    assert outcome == "failed" and "expected 42.0" in reason and code
    assert score_answer(CRASH, "q", 42.0)[0] == "failed"
    assert score_answer("no tags here", "q", 42.0)[0] == "failed"


def test_an_answer_the_code_filter_rejects_is_unverified_not_failed():
    outcome, reason, _ = score_answer(GOOD.replace("<MODEL>", "<MODEL>import sys\n"), "q", 42.0)
    assert outcome == "unverified" and reason == "rejected: disallowed import: sys"


def test_export_eval_writes_one_row_per_problem(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path))
    con = duckdb.connect(str(tmp_path / "formulation.duckdb"))
    con.execute("CREATE SCHEMA eval")
    con.execute(
        "CREATE TABLE eval.bench (problem_id VARCHAR PRIMARY KEY, source_row INTEGER, description VARCHAR, answer DOUBLE, problem_type VARCHAR, description_sha256 VARCHAR, raw JSON)"
    )
    con.execute("INSERT INTO eval.bench VALUES ('bench-000', 0, 'desc one', 12.5, 'Knapsack', 'x', '{}')")
    con.execute("INSERT INTO eval.bench VALUES ('bench-001', 1, 'desc two', NULL, 'NLP', 'y', '{}')")
    out = tmp_path / "eval_data.jsonl"
    assert export_eval(con, out) == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {
        "problem_id": "bench-000",
        "source": "bench",
        "description": "desc one",
        "answer": 12.5,
        "problem_type": "Knapsack",
    }
    assert rows[1]["answer"] is None
    con.close()


def test_run_eval_scores_and_summarizes(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text(
        json.dumps({"problem_id": "p1", "source": "bench", "description": "q1", "answer": 42.0, "problem_type": "K"})
        + "\n"
        + json.dumps({"problem_id": "p2", "source": "bench", "description": "q2", "answer": 42.0, "problem_type": "K"})
        + "\n"
        + json.dumps({"problem_id": "p3", "source": "other", "description": "q3", "answer": None, "problem_type": "N"})
        + "\n"
    )
    answers = tmp_path / "answers.jsonl"
    answers.write_text(
        json.dumps({"problem_id": "p1", "text": GOOD}) + "\n" + json.dumps({"problem_id": "p2", "text": WRONG}) + "\n"
    )
    out = tmp_path / "results.jsonl"
    summary = run_eval(data, answers, out, limit=None)
    assert summary == {"bench": {"passed": 1, "failed": 1}, "other": {"unverified": 1}}
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["outcome"] for r in rows] == ["passed", "failed", "unverified"]


@pytest.mark.parametrize(
    ("objective", "answer", "matched"),
    [
        (66.3684, 66.37, True),
        (66.36, 66.37, False),
        (0.00005, 0.0, True),
        (0.0002, 0.0, False),
        (-120.004, -120.0, True),
    ],
)
def test_matches_answer_allows_the_rounding_of_stored_answers(objective, answer, matched):
    assert matches_answer(objective, answer) is matched


def test_score_answer_rounded_gold_timeout_and_question_data(monkeypatch):
    assert score_answer(GOOD.replace("42.0", "41.99842"), "q", 42.0)[0] == "passed"
    monkeypatch.setattr(score_benchmarks, "run_candidate", partial(run_candidate, timeout_s=1))
    hang = "<PARADIGM>milp</PARADIGM><MODEL>import time\ndef solve(data):\n    time.sleep(5)</MODEL>"
    assert score_answer(hang, "q", 42.0)[:2] == ("unverified", "timeout")
    reads = "<PARADIGM>milp</PARADIGM><MODEL>def solve(data):\n    return {'status': 'optimal', 'objective': len(data['question']), 'solution': None}</MODEL>"
    assert score_answer(reads, "abc", 3.0)[0] == "passed"


def test_model_request_uses_served_model_and_excludes_gold():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "served-checkpoint"
        assert body["temperature"] == 0.0 and body["seed"] == 7
        assert body["max_tokens"] == 2048
        user_message = body["messages"][-1]["content"]
        assert "Describe and solve the routing problem." in user_message
        assert "887766" not in request.content.decode()
        return httpx.Response(200, json={"choices": [{"message": {"content": GOOD}}]})

    with httpx.Client(base_url="http://localhost:8000/v1/", transport=httpx.MockTransport(respond)) as client:
        answer = request_answer(
            client,
            "served-checkpoint",
            7,
            2048,
            {"problem_id": "item", "description": "Describe and solve the routing problem.", "answer": 887766},
        )
    assert answer == {"problem_id": "item", "text": GOOD}


def test_model_command_scores_endpoint_responses_and_skips_unlabeled_tasks(tmp_path, monkeypatch):
    def respond(request: httpx.Request) -> httpx.Response:
        assert "labeled question" in request.content.decode()
        assert "task without gold" not in request.content.decode()
        return httpx.Response(200, json={"choices": [{"message": {"content": GOOD}}]})

    def candidate(code: str, instances: list[dict]) -> CandidateRun:
        assert "42.0" in code and instances == [{"question": "labeled question"}]
        return CandidateRun([{"ok": {"status": "optimal", "objective": 42.0}}], None)

    monkeypatch.setattr(
        "src.eval.score_benchmarks.httpx.Client", partial(httpx.Client, transport=httpx.MockTransport(respond))
    )
    monkeypatch.setattr("src.eval.score_benchmarks.run_candidate", candidate)
    args = argparse.Namespace(
        data=tmp_path / "benchmark.jsonl",
        answers=tmp_path / "answers.jsonl",
        out=tmp_path / "results.jsonl",
        endpoint="http://localhost:8000/v1/",
        model="test",
        limit=None,
        workers=2,
        seed=0,
        max_tokens=8192,
    )
    problems = [
        {"problem_id": "p1", "source": "bench", "description": "labeled question", "answer": 42.0},
        {"problem_id": "p2", "source": "bench", "description": "task without gold", "answer": None},
    ]
    args.data.write_text("\n".join(map(json.dumps, problems)))
    assert run_model(args) == {"bench": {"passed": 1, "unverified": 1}}
    assert json.loads(args.answers.read_text()) == {"problem_id": "p1", "text": GOOD}
    assert json.loads(args.out.read_text().splitlines()[1])["reason"] == "no stored answer"
