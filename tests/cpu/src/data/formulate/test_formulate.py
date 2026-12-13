import json

import duckdb
import pytest
import yaml

from src.data.formulate import formulate as formulate_module
from src.data.formulate.formulate import (
    FEWSHOT_DIR,
    HINTS_PATH,
    Candidate,
    Teacher,
    _earlier_answers,
    _pending,
    _pending_numbered,
    _pending_verification,
    extract_code,
    fewshot_messages,
    formulate_pending,
    gets_hint,
    teacher_hint,
    verify_pending,
    verify_problem,
)
from src.data.formulate.response_format import numbers_in_text_flaw, numbers_in_text_request
from src.data.formulate.score_candidate import run_candidate
from src.data.generate_problem_framework.problem_types import Instance, Problem, Result, Spec
from src.data.paradigms import PARADIGMS
from src.data.paradigms.solver_status import OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, write_problem, write_rule_instances
from src.data.problem_samples.sample_store import ensure_problem_samples
from tests.cpu.src.data.formulate.test_score_candidate import CORRECT, FAMILY, INSTANCES, SPEC

PROBLEM = Problem(
    "assignment", Spec("min_cost", ()), (Instance({"n_agents": 1}, Result(OPTIMAL, 7, {"assign": [0]})),)
)


def test_extract_code():
    answer = "<PARADIGM>MILP</PARADIGM>\n<MODEL>\n```python\ndef solve(data):\n    return 1\n```\n</MODEL>"
    assert extract_code(answer, "milp") == "def solve(data):\n    return 1"
    assert extract_code(answer, "cp") is None
    assert extract_code("def solve(data): ...", "milp") is None


def test_every_paradigm_has_fewshot_examples():
    for paradigm in PARADIGMS:
        messages = fewshot_messages(paradigm)
        assert len(messages) >= 4
        assert [m["role"] for m in messages[:2]] == ["user", "assistant"]


@pytest.mark.parametrize("paradigm", ["milp", "cp", "maxsat"])
def test_fewshot_answers_run_and_reach_the_stated_optimum(paradigm):
    examples = yaml.safe_load((FEWSHOT_DIR / f"{paradigm}.yaml").read_text())
    assert examples
    for example in examples:
        code = extract_code(example["answer"], paradigm)
        assert code is not None
        (result,) = run_candidate(code, [example["data"]]).results
        assert result["ok"]["status"] == example["expected"]["status"]
        assert result["ok"]["objective"] == example["expected"]["objective"]


@pytest.mark.parametrize("paradigm", ["milp", "cp"])
def test_numbers_in_text_examples_reach_their_optimum_from_the_text_alone_in_the_trained_form(paradigm):
    examples = yaml.safe_load((FEWSHOT_DIR / f"{paradigm}_numbers.yaml").read_text())
    assert examples
    for example in examples:
        code = extract_code(example["answer"], paradigm)
        assert code is not None
        assert numbers_in_text_flaw(code) is None
        (result,) = run_candidate(code, [{"question": example["description"]}]).results
        assert result["ok"] == {**example["expected"], "solution": None}


@pytest.mark.parametrize("paradigm", ["milp", "cp"])
def test_numbers_in_text_examples_are_asked_as_the_benchmarks_are(paradigm):
    messages = fewshot_messages(paradigm, numbers_in_text=True)
    first = yaml.safe_load((FEWSHOT_DIR / f"{paradigm}_numbers.yaml").read_text())[0]
    assert messages[0]["content"] == numbers_in_text_request(paradigm, first["description"].strip())


def test_a_variant_formulated_in_one_paradigm_is_pending_in_another():
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    write_problem(con, "assignment-s1-00000", PROBLEM)
    con.execute(
        "INSERT INTO problem_samples.descriptions (problem_id, variant, setting, style, model, text)"
        " VALUES ('assignment-s1-00000', 0, 's', 'st', 'm', 'text')"
    )
    con.execute(
        "INSERT INTO problem_samples.candidates (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome)"
        " VALUES ('c0', 'assignment-s1-00000', 0, 'milp', 0, 'm', 'code', 'passed')"
    )
    assert _pending(con, "milp", 10) == []
    assert _pending(con, "cp", 10, ["blending"]) == []
    assert [row[:2] for row in _pending(con, "cp", 10)] == [("assignment-s1-00000", 0)]


@pytest.mark.parametrize("hints", [True, False])
def test_formulate_pending_asks_with_the_family_hint_only_when_told(tmp_path, monkeypatch, hints):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path))
    with duckdb.connect(str(tmp_path / "formulation.duckdb")) as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        write_problem(con, "assignment-s1-00000", PROBLEM)
        con.execute(
            "INSERT INTO problem_samples.descriptions (problem_id, variant, setting, style, model, text)"
            " VALUES ('assignment-s1-00000', 0, 's', 'st', 'm', 'text')"
        )
    asked = []

    def answer(paradigm, problem_id, variant, text, spec, family, instances, teacher, first_attempt, hints):
        asked.append((first_attempt, hints))
        return [Candidate(problem_id, variant, first_attempt, "code", "passed", None, 0, 0, 0.0, "m")]

    monkeypatch.setattr(formulate_module, "formulate", answer)
    monkeypatch.setattr(formulate_module, "_require_solver", lambda paradigm: None)
    assert formulate_pending("cp", 10, 1, hints=hints) == {"passed": 1}
    assert asked == [(0, hints)]


def _numbered_problem() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    write_problem(con, "assignment-s1-00000", PROBLEM)
    con.execute(
        "INSERT INTO problem_samples.numbered_descriptions (problem_id, data, true_optimum, setting, style, model, text)"
        " VALUES ('assignment-s1-00000', '{\"n\": 1}', 7, 's', 'st', 'm', 'Worker 0 costs 7.')"
    )
    return con


def test_a_numbered_story_waits_for_a_verified_formulation_and_an_unaided_answer_does_not_count():
    con = _numbered_problem()
    assert _pending_numbered(con, "milp", 10, None) == []
    con.execute(
        "INSERT INTO problem_samples.verified_formulations VALUES ('assignment-s1-00000', 'milp', 'v0', 'code', 7)"
    )
    con.execute(
        "INSERT INTO problem_samples.numbered_candidates (candidate_id, problem_id, paradigm, attempt, model, code, outcome)"
        " VALUES ('c0', 'assignment-s1-00000', 'milp', 0, 'm', 'old', 'passed')"
    )
    [row] = _pending_numbered(con, "milp", 10, None)
    assert (row[0], row[5], row[6], row[7], row[8], row[9]) == ("assignment-s1-00000", 7, '{"n": 1}', "v0", "code", 1)
    assert _pending_numbered(con, "milp", 10, ["blending"]) == []
    assert _pending_numbered(con, "cp", 10, None) == []
    con.execute(
        "INSERT INTO problem_samples.numbered_candidates"
        " (candidate_id, problem_id, paradigm, attempt, model, code, outcome, based_on)"
        " VALUES ('c1', 'assignment-s1-00000', 'milp', 1, 'm', 'new', 'failed', 'v0')"
    )
    assert _pending_numbered(con, "milp", 10, None) == []


def test_verification_waits_for_rule_instances_and_takes_the_first_story_and_next_attempt():
    con = _numbered_problem()
    for variant in (1, 0):
        con.execute(
            "INSERT INTO problem_samples.descriptions (problem_id, variant, setting, style, model, text)"
            f" VALUES ('assignment-s1-00000', {variant}, 's', 'st', 'm', 'story {variant}')"
        )
    con.execute(
        "INSERT INTO problem_samples.candidates (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome)"
        " VALUES ('c0', 'assignment-s1-00000', 0, 'milp', 1, 'm', 'code', 'failed')"
    )
    assert _pending_verification(con, "milp", 10) == []
    write_rule_instances(con, "assignment-s1-00000", (), 3, 3)
    [row] = _pending_verification(con, "milp", 10)
    assert row[0] == "assignment-s1-00000" and row[4:] == (0, "story 0", 2)
    assert _pending_verification(con, "milp", 10, ["assignment-s1-00000"]) == [row]
    assert _pending_verification(con, "milp", 10, ["assignment-s1-00001"]) == []
    assert _pending_verification(con, "milp", 10, families=["assignment"]) == [row]
    assert _pending_verification(con, "milp", 10, families=["knapsack"]) == []
    con.execute(
        "INSERT INTO problem_samples.verified_formulations VALUES ('assignment-s1-00000', 'milp', 'v0', 'code', 7)"
    )
    assert _pending_verification(con, "milp", 10) == []


def test_split_gives_a_stable_half_of_the_problems_their_hint():
    ids = [f"knapsack-s1-{i:05d}" for i in range(400)]
    hinted = [pid for pid in ids if gets_hint(pid, "split")]
    assert 160 < len(hinted) < 240
    assert hinted == [pid for pid in ids if gets_hint(pid, "split")]
    assert all(gets_hint(pid, "on") and not gets_hint(pid, "off") for pid in ids)


def test_the_hint_gives_the_concept_and_its_form_in_the_requested_paradigm():
    hint = json.loads(HINTS_PATH.read_text())["set_cover"]
    text = teacher_hint("set_cover", "milp")
    assert hint["concept"] in text and hint["milp"] in text and hint["cp"] not in text


def test_without_a_teacher_verification_only_rechecks_earlier_answers():
    wrong = CORRECT.replace('banned = {tuple(p) for p in data["forbidden"]}', "banned = set()")
    args = ("milp", "p", FAMILY, SPEC, INSTANCES)
    assert verify_problem(*args, [("w", wrong), ("r", CORRECT)], (0, "story", 0), None)[1:] == ([], ("r", CORRECT))
    assert verify_problem(*args, [("w", wrong)], (0, "story", 0), None)[1:] == ([], None)


def test_only_a_re_grade_without_a_teacher_retries_answers_that_failed_the_solution_check():
    con = _numbered_problem()
    con.executemany(
        "INSERT INTO problem_samples.candidates"
        " (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome, failure_reason)"
        " VALUES (?, 'assignment-s1-00000', 0, 'milp', ?, 'm', ?, ?, ?)",
        [
            ("check", 0, "a", "failed", "1/5 instances failed; first: solution violates a constraint or is malformed"),
            ("objective", 1, "b", "failed", "1/5 instances failed; first: objective 8.0, expected 7"),
            ("pass", 2, "c", "passed", None),
        ],
    )
    assert _earlier_answers(con, "milp", "assignment-s1-00000", False) == [("pass", "c")]
    assert _earlier_answers(con, "milp", "assignment-s1-00000", True) == [("pass", "c"), ("check", "a")]


def _run_cli(monkeypatch, *argv):
    calls = {}
    for name in ("verify_pending", "formulate_pending", "formulate_numbered_pending"):
        monkeypatch.setattr(formulate_module, name, lambda *a, _n=name, **k: calls.setdefault(_n, (a, k)) and {})
    monkeypatch.setattr("sys.argv", ["formulate", "--paradigm", "milp", "--limit", "5", *argv])
    formulate_module.main()
    return calls


@pytest.mark.parametrize("teacher", ["openrouter", "openrouter/", "/model"])
def test_a_teacher_without_provider_and_model_is_refused(monkeypatch, teacher):
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, "--teacher", teacher)


def test_every_mode_gets_the_families_teacher_and_hints_it_was_given(monkeypatch):
    (args, kwargs) = _run_cli(monkeypatch, "--verify", "--family", "knapsack", "--hints", "split")["verify_pending"]
    assert kwargs == {"hints": "split", "families": ["knapsack"]} and args[3] == formulate_module.DEFAULT_TEACHER
    (args, kwargs) = _run_cli(monkeypatch, "--family", "knapsack", "--teacher", "p/m", "--hints", "on")[
        "formulate_pending"
    ]
    assert kwargs == {"families": ["knapsack"], "teacher": Teacher("p", "m"), "hints": True}
    (args, kwargs) = _run_cli(monkeypatch, "--numbers-in-text", "--family", "knapsack", "--teacher", "p/m")[
        "formulate_numbered_pending"
    ]
    assert args[3:] == (["knapsack"], Teacher("p", "m"))


@pytest.mark.parametrize(
    "argv",
    [
        ("--teacher", "none"),
        ("--numbers-in-text", "--teacher", "none"),
        ("--hints", "split"),
        ("--numbers-in-text", "--hints", "on"),
    ],
)
def test_a_flag_a_mode_cannot_honour_is_refused(monkeypatch, argv):
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, *argv)


def test_a_problem_whose_earlier_answers_all_fail_the_rule_check_records_them(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path))
    with duckdb.connect(str(tmp_path / "formulation.duckdb")) as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        write_problem(con, "assignment-s1-00000", PROBLEM)
        write_rule_instances(con, "assignment-s1-00000", (), 3, 3)
        con.execute(
            "INSERT INTO problem_samples.descriptions (problem_id, variant, setting, style, model, text)"
            " VALUES ('assignment-s1-00000', 0, 's', 'st', 'm', 'text')"
        )
        con.execute(
            "INSERT INTO problem_samples.candidates"
            " (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome)"
            " VALUES ('c0', 'assignment-s1-00000', 0, 'milp', 0, 'm', 'code', 'passed')"
        )
    monkeypatch.setattr(formulate_module, "_require_solver", lambda paradigm: None)
    monkeypatch.setattr(formulate_module, "verify_problem", lambda paradigm, pid, *rest: (pid, [], None))
    assert verify_pending("milp", 10, 1, None) == {"reused": 0, "new": 0, "none": 1}
    with duckdb.connect(str(tmp_path / "formulation.duckdb")) as con:
        rows = con.execute("SELECT candidate_id, problem_id, paradigm FROM problem_samples.failed_verifications")
        assert rows.fetchall() == [("c0", "assignment-s1-00000", "milp")]
