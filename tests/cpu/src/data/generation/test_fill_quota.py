import duckdb
import pytest

from src.data.generation.fill_quota import (
    DEFAULT_YIELD,
    MIN_TRIED_FOR_YIELD,
    MIN_YIELD,
    QUOTA,
    ROUND_PROBLEMS_CAP,
    Standing,
    answer_plan,
    family_standing,
    fresh_problems,
    problems_to_answer,
    split_both,
    unverified_answers,
)
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples


def test_problems_verified_in_both_paradigms_fill_milp_first_and_count_once():
    assert split_both(milp_only=QUOTA - 2, cp_only=10, both=5, quota=QUOTA) == {"milp": QUOTA, "cp": 13}
    assert split_both(milp_only=QUOTA + 50, cp_only=10, both=5, quota=QUOTA) == {"milp": QUOTA + 50, "cp": 15}


def test_problems_to_answer_covers_the_shortfall_at_the_yield_and_is_capped():
    assert problems_to_answer(100, 0.5) == 200
    assert problems_to_answer(40, 0.0) == int(40 / MIN_YIELD)
    assert problems_to_answer(10**6, 0.9) == ROUND_PROBLEMS_CAP


def test_the_plan_covers_only_the_chosen_short_families_at_most_cap_each():
    zero = {"milp": 0, "cp": 0}
    standing = {
        "tsp": Standing({"milp": 0, "cp": QUOTA}, zero, zero),
        "diet": Standing(zero, zero, zero),
        "knapsack": Standing(zero, zero, zero),
    }
    assert answer_plan(standing, ["tsp", "diet"], 30) == {
        ("tsp", "milp"): 30,
        ("diet", "milp"): 30,
        ("diet", "cp"): 30,
    }


def test_the_yield_defaults_until_enough_problems_were_answered():
    few = Standing({"milp": 0, "cp": 0}, {"milp": MIN_TRIED_FOR_YIELD - 1, "cp": 0}, {"milp": 0, "cp": 0})
    assert few.yield_of("milp") == DEFAULT_YIELD
    enough = Standing({"milp": 0, "cp": 0}, {"milp": 40, "cp": 0}, {"milp": 30, "cp": 0})
    assert enough.yield_of("milp") == pytest.approx(0.75)


@pytest.fixture
def con(tmp_path):
    with duckdb.connect(str(tmp_path / "db.duckdb")) as con:
        ensure_problem_frameworks(con)
        ensure_problem_samples(con)
        yield con


def _problem(con, problem_id, family="tsp", split="train", answered=(), verified=(), described=True):
    con.execute(
        "INSERT INTO problem_frameworks.problems VALUES (?, 'x', ?, 'min_cost', '[]', 'generated', ?)",
        [problem_id, family, split],
    )
    if described:
        con.execute(
            "INSERT INTO problem_samples.descriptions VALUES (?, 0, 'x', 'x', 'x', 'story', NULL, NULL, NULL)",
            [problem_id],
        )
    for paradigm in answered:
        con.execute(
            "INSERT INTO problem_samples.candidates VALUES (?, ?, 0, ?, 0, 'x', 'code', 'passed', NULL, NULL, NULL, NULL)",
            [f"{paradigm}/{problem_id}", problem_id, paradigm],
        )
    for paradigm in verified:
        con.execute(
            "INSERT INTO problem_samples.verified_formulations VALUES (?, ?, 'x', 'code', 5)", [problem_id, paradigm]
        )


def test_standing_counts_only_train_problems_verified_by_the_rule_check(con):
    _problem(con, "a", answered=["milp", "cp"], verified=["milp", "cp"])
    _problem(con, "b", answered=["milp"], verified=["milp"])
    _problem(con, "c", answered=["cp"])
    _problem(con, "d", split="grpo", answered=["cp"], verified=["cp"])
    _problem(con, "e", family="blending", answered=["milp"], verified=["milp"])

    tsp = family_standing(con)["tsp"]

    assert tsp.verified == {"milp": 2, "cp": 0}
    assert tsp.tried == {"milp": 2, "cp": 2}
    assert "blending" not in family_standing(con)


def test_fresh_problems_are_described_unanswered_train_problems_of_the_family(con):
    _problem(con, "fresh")
    _problem(con, "answered", answered=["cp"])
    _problem(con, "undescribed", described=False)
    _problem(con, "heldout", split="eval")
    _problem(con, "other", family="diet")

    assert fresh_problems(con, "tsp") == ["fresh"]


def test_a_resumed_fill_checks_passed_answers_that_are_not_verified_yet(con):
    _problem(con, "a", answered=("milp",))
    _problem(con, "b", answered=("milp",), verified=("milp",))
    _problem(con, "c", answered=("cp",))
    assert unverified_answers(con, "milp") == ["a"]
    assert unverified_answers(con, "cp") == ["c"]


def test_an_answer_that_failed_the_rule_check_is_not_checked_again_but_a_new_answer_is(con):
    _problem(con, "a", answered=("milp",))
    con.execute("INSERT INTO problem_samples.failed_verifications VALUES ('milp/a', 'a', 'milp', 5)")
    assert unverified_answers(con, "milp") == []
    con.execute(
        "INSERT INTO problem_samples.candidates VALUES ('milp/a-2', 'a', 0, 'milp', 1, 'x', 'code', 'passed',"
        " NULL, NULL, NULL, NULL)"
    )
    assert unverified_answers(con, "milp") == ["a"]
