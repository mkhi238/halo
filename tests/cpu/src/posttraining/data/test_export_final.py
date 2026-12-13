import json

import duckdb
import pytest

from src.data.formulate.response_format import (
    SFT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    extract_code,
    format_answer,
    numbers_in_text_request,
    without_solution,
)
from src.data.generation.fill_quota import INTEGER_FAMILIES
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.posttraining.data.export_final import build_final, build_final_native
from src.posttraining.data.final_set import choose, final_split, numbered_picks
from src.posttraining.data.formulation_text import text_flaws
from tests.cpu.src.posttraining.data.test_export_sft import database

__all__ = ["database"]

TEXT = "**Variables**\n- x\n**Objective**\n- min x\n**Constraints**\n- x >= 0"
CODE = """def solve(data):
    total = data["n"]
    return {"status": "optimal", "objective": total,
            "solution": {"picked": [i for i in range(total)]}}
"""


def test_each_chosen_problem_has_one_paradigm_and_both_fill_milp_before_cp():
    verified = {"m": {"milp"}, "c": {"cp"}, "b1": {"milp", "cp"}, "b2": {"milp", "cp"}, "b3": {"milp", "cp"}}
    chosen = choose(verified, 2)
    assert sorted(chosen.values()) == ["cp", "cp", "milp", "milp"]
    assert (chosen["m"], chosen["c"]) == ("milp", "cp")


def test_holdouts_are_about_five_percent_each():
    splits = [final_split(f"p{i}") for i in range(4000)]
    assert 150 < splits.count("val") < 250 and 150 < splits.count("test") < 250


def test_the_solution_entry_becomes_none_and_nothing_else_changes():
    assert without_solution(CODE) == CODE.replace('{"picked": [i for i in range(total)]}', "None")
    with pytest.raises(ValueError, match="solution"):
        without_solution("def solve(data):\n    return 1")


def test_the_training_prompt_asks_for_a_formulation_first():
    assert SFT_SYSTEM_PROMPT != SYSTEM_PROMPT and "markdown formulation" in SFT_SYSTEM_PROMPT


def test_a_text_without_the_headings_or_with_code_is_flawed():
    assert not any(text_flaws(TEXT).values())
    assert any(text_flaws("**Variables**").values())
    assert any(text_flaws(TEXT + "\n```python").values())


def _verified(
    con: duckdb.DuckDBPyConnection, problem_id: str, story: str, paradigm: str = "milp", family: str = "blending"
) -> None:
    con.execute(
        "INSERT INTO problem_frameworks.problems VALUES (?, 'ap', ?, 'min_cost', '[]', 'generated', 'train')",
        [problem_id, family],
    )
    con.executemany(
        "INSERT INTO problem_frameworks.instances VALUES (?, ?, '{\"n\": 3}', 'optimal', 3, '{}')",
        [(f"{problem_id}-{index}", problem_id) for index in range(5)],
    )
    con.execute(
        "INSERT INTO problem_samples.descriptions VALUES (?, 0, 'x', 'x', 'x', ?, 0, 0, 0)", [problem_id, story]
    )
    con.execute(
        "INSERT INTO problem_samples.verified_formulations VALUES (?, ?, 'c0', ?, 5)", [problem_id, paradigm, CODE]
    )


def test_a_final_row_is_formulation_then_code_and_needs_its_text(database):
    _, con = database
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    _verified(
        con,
        "blend",
        "Mix the ores so that the furnace charge meets its grade at the lowest cost.",
        "cp",
        INTEGER_FAMILIES[0],
    )
    with pytest.raises(ValueError, match="formulation text"):
        build_final(con, 1)
    con.execute("INSERT INTO problem_samples.formulation_texts VALUES ('blend', 'cp', 'c0', 'm', ?, 0, 0, 0)", [TEXT])

    rows, audit = build_final(con, 1)

    [row] = rows[final_split("blend")]
    system, user, answer = (message["content"] for message in row["prompt"])
    assert system == SFT_SYSTEM_PROMPT and "`n` = 3" in user
    assert answer.startswith(TEXT + "\n\n<PARADIGM>CP</PARADIGM>")
    code = extract_code(answer, "cp")
    assert '"solution": None' in code and "data = {'n': 3}" in code
    assert audit["dropped"] == {} and row["true_optimum"] == 3


def test_a_milp_data_in_code_row_is_dropped_for_its_literal_data_dict(database):
    _, con = database
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    _verified(con, "blend", "Mix the ores so that the furnace charge meets its grade at the lowest cost.")
    con.execute(
        "INSERT INTO problem_samples.formulation_texts VALUES ('blend', 'milp', 'c0', 'm', ?, 0, 0, 0)", [TEXT]
    )

    rows, audit = build_final(con, 1)

    assert not any(rows.values())
    assert audit["dropped"] == {"solve assigns a literal data = {...} dict": 1}


LONG_DOC = (
    "We formulate this continuous resource optimization problem by defining a single decision variable "
    "representing the production quantity subject to the stated minimum requirement, and solve it directly "
    "with scipy.optimize.milp using clean numpy arrays."
)
CLEAN_NATIVE_ROUNDED_MILP = f'''import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def solve(question):
    """{LONG_DOC}"""
    result = milp(
        np.array([1.5]),
        constraints=[LinearConstraint(np.array([[1.0]]), np.array([2.0]), np.array([np.inf]))],
        integrality=np.array([0]),
        bounds=Bounds(np.array([0.0]), np.array([np.inf])),
    )
    return {{"status": "optimal", "objective": round(result.fun), "solution": {{"x": 2.0}}}}
'''
DIRTY_DATA_DICT_MILP = f'''def solve(question):
    """{LONG_DOC}"""
    data = {{"x": 3.0}}
    return {{"status": "optimal", "objective": data["x"], "solution": None}}
'''
CLEAN_NATIVE_CP = f'''def solve(question):
    """{LONG_DOC}"""
    return {{"status": "optimal", "objective": 5.0, "solution": None}}
'''


def _insert_numbered(
    con: duckdb.DuckDBPyConnection,
    problem_id: str,
    story: str,
    paradigm: str,
    code: str,
    optimum: float = 3.0,
    based_on: str | None = "v0",
    attempt: int = 0,
    family: str = "blending",
) -> None:
    con.execute(
        "INSERT OR IGNORE INTO problem_frameworks.problems VALUES (?, 'ap', ?, 'min_cost', '[]', 'generated', 'train')",
        [problem_id, family],
    )
    con.executemany(
        "INSERT OR IGNORE INTO problem_frameworks.instances VALUES (?, ?, '{\"n\": 3}', 'optimal', ?, '{}')",
        [(f"{problem_id}-{index}", problem_id, optimum) for index in range(5)],
    )
    con.execute(
        "INSERT OR IGNORE INTO problem_samples.numbered_descriptions VALUES (?, '{\"n\": 3}', ?, 's', 's', 'm', ?, 0, 0, 0)",
        [problem_id, optimum, story],
    )
    cid = f"{paradigm}/{problem_id}-numbers-a{attempt}"
    con.execute(
        "INSERT INTO problem_samples.numbered_candidates VALUES (?, ?, ?, ?, 'm', ?, 'passed', NULL, 0, 0, 0, ?)",
        [cid, problem_id, paradigm, attempt, code, based_on],
    )


def test_numbered_picks_uses_integer_quota_lp_families_and_cp_cap(database, monkeypatch):
    _, con = database
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    monkeypatch.setattr("src.posttraining.data.final_set.QUOTA", 1)
    # LP family keeps all MILP rows (unaided + rule-verified preferred per problem) regardless of QUOTA.
    _insert_numbered(
        con, "p-lp1", "Blend ore one at 1.5 dollars per unit.", "milp", DIRTY_DATA_DICT_MILP, 3.0, None, 0, "blending"
    )
    _insert_numbered(
        con,
        "p-lp1",
        "Blend ore one at 1.5 dollars per unit.",
        "milp",
        CLEAN_NATIVE_ROUNDED_MILP,
        3.0,
        "v1",
        1,
        "blending",
    )
    _insert_numbered(
        con,
        "p-lp2",
        "Blend ore two at 1.5 dollars per unit.",
        "milp",
        CLEAN_NATIVE_ROUNDED_MILP,
        3.0,
        "v2",
        0,
        "blending",
    )
    # Integer family uses choose(..., QUOTA=1): 1 MILP + 1 CP across both-paradigm problems, dropping surplus.
    for idx, pid in enumerate(("p-int1", "p-int2", "p-int3")):
        story = f"Pack distinct integer lot number {idx} with minimum waste."
        _insert_numbered(con, pid, story, "milp", CLEAN_NATIVE_ROUNDED_MILP, 3.0, f"vm{idx}", 0, "knapsack")
        _insert_numbered(con, pid, story, "cp", CLEAN_NATIVE_CP, 5.0, f"vc{idx}", 0, "knapsack")
    # Second integer family adds a CP-only problem to verify cp_cap across families.
    _insert_numbered(
        con,
        "p-cp-extra",
        "Assign six clinic nurses across three wards.",
        "cp",
        CLEAN_NATIVE_CP,
        5.0,
        "vcp",
        0,
        "assignment",
    )

    picks, audit = numbered_picks(con)
    by_id = {p.problem_id: p for p in picks}
    assert {"p-lp1", "p-lp2"} <= set(by_id) and by_id["p-lp1"].based_on == "v1"
    knapsack = [p for p in picks if p.family == "knapsack"]
    assert sorted(p.paradigm for p in knapsack) == ["cp", "milp"]
    assert sum(p.paradigm == "cp" for p in picks) == 2
    assert audit["numbered_rule_verified"] == len(picks) and audit["numbered_unaided"] == 0

    capped, _ = numbered_picks(con, cp_cap=1)
    assert sum(p.paradigm == "cp" for p in capped) == 1


def test_build_final_native_unrounds_filters_hygiene_and_audits_outside(database, tmp_path):
    _, con = database
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    story = "A workshop must manufacture at least two kilograms of alloy at 1.5 dollars per kilogram."
    _insert_numbered(con, "p-clean", story, "milp", CLEAN_NATIVE_ROUNDED_MILP, 3.0, "v1", 0)
    _insert_numbered(
        con,
        "p-dirty",
        "Another distinct workshop orders three copper rods.",
        "milp",
        DIRTY_DATA_DICT_MILP,
        3.0,
        "v2",
        0,
    )

    with pytest.raises(ValueError, match="formulation text"):
        build_final_native(con, 1)

    for pid in ("p-clean", "p-dirty"):
        con.execute(
            "INSERT INTO problem_samples.formulation_texts VALUES (?, 'milp', 'c0', 'm', ?, 0, 0, 0)", [pid, TEXT]
        )

    # Pick an outside problem_id whose final_split is 'train' so we can test cross-split & benchmark overlap too.
    train_id = next(f"optmath_native-{i}" for i in range(100) if final_split(f"optmath_native-{i}") == "train")
    val_id = next(f"optmath_native-{i}" for i in range(100) if final_split(f"optmath_native-{i}") == "val")
    outside_path = tmp_path / "outside.jsonl"
    outside_rows = [
        {
            "sample_id": f"milp/{train_id}/numbers",
            "problem_id": train_id,
            "paradigm": "milp",
            "family": "optmath_train",
            "source": "optmath_train",
            "true_optimum": 3.0,
            "prompt": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": numbers_in_text_request("milp", "Produce at least 2 tons of steel at 1.5 each."),
                },
                {"role": "assistant", "content": f"{TEXT}\n\n{format_answer('milp', CLEAN_NATIVE_ROUNDED_MILP)}"},
            ],
        },
        {
            "sample_id": f"milp/{val_id}/numbers",
            "problem_id": val_id,
            "paradigm": "milp",
            "family": "optmath_train",
            "source": "optmath_train",
            "true_optimum": 3.0,
            "prompt": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": numbers_in_text_request(
                        "milp", "Distinct bakery buys flour at 1.5 per sack needing 2 sacks."
                    ),
                },
                {"role": "assistant", "content": f"{TEXT}\n\n{format_answer('milp', CLEAN_NATIVE_ROUNDED_MILP)}"},
            ],
        },
        {
            "sample_id": "milp/optmath_native-dup/numbers",
            "problem_id": next(
                f"optmath_native-dup-{i}" for i in range(100) if final_split(f"optmath_native-dup-{i}") == "train"
            ),
            "paradigm": "milp",
            "family": "optmath_train",
            "source": "optmath_train",
            "true_optimum": 3.0,
            "prompt": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": numbers_in_text_request(
                        "milp", "Distinct bakery buys flour at 1.5 per sack needing 2 sacks."
                    ),
                },
                {"role": "assistant", "content": f"{TEXT}\n\n{format_answer('milp', CLEAN_NATIVE_ROUNDED_MILP)}"},
            ],
        },
    ]
    outside_path.write_text("".join(json.dumps(r) + "\n" for r in outside_rows), encoding="utf-8")

    rows, audit = build_final_native(con, 2, outside_paths=(outside_path,))

    all_sft = rows["train"] + rows["val"] + rows["test"]
    kept_ids = {r["problem_id"] for r in all_sft}
    assert kept_ids == {"p-clean", train_id, val_id}
    assert audit["excluded_outside_cross_split_overlap_problems"] == 1
    assert any("literal data" in k for k in audit["dropped"])
    for row in all_sft:
        user = row["prompt"][1]["content"]
        code = extract_code(row["prompt"][2]["content"], "milp")
        assert "Values:" not in user
        assert "round(result.fun)" not in code and "float(result.fun)" in code
        assert '"solution": None' in code
