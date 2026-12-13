import json

import duckdb
import pytest
from datasets import load_from_disk

from src.data.formulate.response_format import numbers_in_text_request
from src.data.generate_numbers.generate_numbers import INSTANCES_PER_PROBLEM
from src.data.problem_frameworks import problem_store
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.eval import benchmark_overlap
from src.posttraining.data import export_sft
from src.posttraining.data.build_sft_dataset import package_dataset

BENCHMARK = (
    "The repair depot dispatches crews from five stations to inspect electrical equipment across a group of "
    "remote industrial sites. Each scheduled visit requires one qualified crew with enough spare inspection "
    "time after accounting for the outward and return journeys."
)
HELDOUT = "Arrange lecture rooms so student cohorts can complete their afternoon courses without schedule clashes."


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "samples.duckdb"

    def load_sources(group):
        assert group == "eval"
        return {"reference": {"rows": 1}}

    monkeypatch.setattr(benchmark_overlap, "load_sources", load_sources)
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA eval")
        con.execute("CREATE TABLE eval.reference (description VARCHAR)")
        con.execute("INSERT INTO eval.reference VALUES (?)", [BENCHMARK])
        yield path, con


def _add(con, paradigm, problem_id, description, *, split=None, source="generated", outcome="passed", variant=0):
    ensure_problem_frameworks(con)
    ensure_problem_samples(con)
    con.execute(
        "INSERT OR IGNORE INTO problem_frameworks.problems VALUES (?, 'ap', 'assignment', 'min_cost', '[]', ?, ?)",
        [problem_id, source, split],
    )
    con.executemany(
        "INSERT OR IGNORE INTO problem_frameworks.instances VALUES (?, ?, '{}', 'optimal', 0, '{}')",
        [(f"{problem_id}-{index}", problem_id) for index in range(INSTANCES_PER_PROBLEM)],
    )
    con.execute(
        "INSERT INTO problem_samples.descriptions VALUES (?, ?, 'x', 'x', 'x', ?, NULL, NULL, NULL)",
        [problem_id, variant, description],
    )
    con.execute(
        "INSERT INTO problem_samples.candidates VALUES (?, ?, ?, ?, 0, 'x', ?, ?, NULL, NULL, NULL, NULL)",
        [f"{paradigm}/{problem_id}-{variant}", problem_id, variant, paradigm, "def solve(data): return {}", outcome],
    )


def test_case_rows_carry_only_the_optimal_instances(database):
    _, con = database
    _add(con, "milp", "rl", "Schedule technicians across clinics to cover weekend shifts.", split="grpo")
    con.execute(
        "UPDATE problem_frameworks.instances SET status = 'infeasible', true_optimum = NULL WHERE instance_id = 'rl-1'"
    )

    rows, _ = export_sft.build_export(con)

    assert [i["instance_id"] for i in rows["grpo"][0]["instances"]] == [
        f"rl-{index}" for index in range(INSTANCES_PER_PROBLEM) if index != 1
    ]


def test_audit_keeps_pairs_and_blocks_overlapping_problem_ids(database):
    _, con = database
    _add(con, "milp", "holdout", HELDOUT, split="eval")
    _add(con, "cp", "holdout", "Allocate lessons to classrooms without conflicts.", variant=1)
    _add(con, "milp", "duplicate", HELDOUT.upper() + " !!", split="train")
    _add(con, "cp", "duplicate", "A distinct rewording of the scheduled lessons.", variant=1)
    _add(con, "milp", "benchmark-copy", BENCHMARK.replace("depot", "facility"), split="train")
    _add(con, "cp", "benchmark-copy", "A distinct rewording of the dispatch question.", variant=1)
    _add(con, "milp", "clean", "Pack different picnic supplies into a small bag.", split="train")
    _add(con, "milp", "clean", "Pack more objects into a small bag.", variant=1, outcome="unverified")
    _add(
        con,
        "cp",
        "outside",
        "Outside data without an audited verification procedure.",
        split="eval",
        source="optmath_train",
    )

    rows, audit = export_sft.build_export(con)

    assert rows["val"] == []
    assert [(row["problem_id"], row["paradigm"]) for row in rows["heldout"]] == [
        ("holdout", "milp"),
        ("holdout", "cp"),
    ]
    assert [row["problem_id"] for row in rows["train"]] == ["clean"]
    assert audit["excluded_benchmark_overlap_by_table"] == {"reference": 1}
    assert audit["excluded_cross_split_overlap_problems"] == 1
    assert audit["excluded_external_problem_rows"] == {"optmath_train": 1}
    assert audit["problems_by_split_and_paradigms"] == {
        "val": {},
        "heldout": {"cp+milp": 1},
        "grpo": {},
        "train": {"milp": 1},
    }
    messages = rows["train"][0]["prompt"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]
    assert "Requested paradigm: MILP" in messages[1]["content"]
    assert messages[2]["content"] == "<PARADIGM>MILP</PARADIGM>\n<MODEL>def solve(data): return {}</MODEL>"


def test_grpo_problems_export_prompts_with_instances_and_never_reach_sft(database):
    _, con = database
    _add(con, "milp", "rl", "Schedule technicians across clinics to cover weekend shifts.", split="grpo")
    _add(con, "milp", "sft", "Allocate crates to delivery vans based on weight.", split="train")

    rows, audit = export_sft.build_export(con)

    assert [row["problem_id"] for row in rows["train"]] == ["sft"]
    assert [row["problem_id"] for row in rows["grpo"]] == ["rl"]
    assert [message["role"] for message in rows["grpo"][0]["prompt"]] == ["system", "user"]
    assert len(rows["grpo"][0]["instances"]) == INSTANCES_PER_PROBLEM
    assert audit["files"]["grpo"]["name"] == "grpo.jsonl"


def test_validation_comes_from_train_problems_and_never_from_the_test_problems(database):
    _, con = database
    assert export_sft.is_validation("p13") and not export_sft.is_validation("p0")
    _add(con, "milp", "p13", "Route two trucks through five depots at the lowest fuel cost.", split="train")
    _add(con, "milp", "p0", "Allocate crates to delivery vans based on weight.", split="train")
    _add(con, "milp", "test", HELDOUT, split="eval")

    rows, _ = export_sft.build_export(con)

    assert [row["problem_id"] for row in rows["val"]] == ["p13"]
    assert [row["problem_id"] for row in rows["train"]] == ["p0"]
    assert [row["problem_id"] for row in rows["heldout"]] == ["test"]
    assert rows["val"][0]["prompt"][-1]["role"] == "assistant"


def test_validation_slice_is_about_val_percent_of_train_problems():
    ids = [f"problem-{index}" for index in range(2000)]
    share = sum(export_sft.is_validation(problem_id) for problem_id in ids) / len(ids)
    assert share == pytest.approx(export_sft.VAL_PERCENT / 100, abs=0.03)


def test_a_train_problem_copying_a_grpo_problem_is_excluded(database):
    _, con = database
    _add(con, "milp", "rl", HELDOUT, split="grpo")
    _add(con, "milp", "copy", HELDOUT.upper() + " !!", split="train")

    rows, audit = export_sft.build_export(con)

    assert rows["train"] == []
    assert audit["excluded_cross_split_overlap_problems"] == 1


def test_split_for_is_stable_and_covers_all_three_splits():
    ids = [f"problem-{index}" for index in range(2000)]
    first = [problem_store.split_for(problem_id) for problem_id in ids]

    assert first == [problem_store.split_for(problem_id) for problem_id in ids]
    shares = {split: first.count(split) / len(ids) for split in problem_store.SPLITS}
    assert shares["eval"] == pytest.approx(problem_store.EVAL_PERCENT / 100, abs=0.03)
    assert shares["grpo"] == pytest.approx(problem_store.GRPO_PERCENT / 100, abs=0.03)


def test_assign_splits_fills_only_missing_generated_problems(database):
    _, con = database
    _add(con, "milp", "unset", "Allocate crates to delivery vans based on weight.")
    _add(con, "milp", "fixed", "Pack picnic supplies into a small bag.", split="eval")
    _add(con, "cp", "outside", "Outside data row.", source="optmath_train")

    assert problem_store.assign_splits(con) == 1

    stored = dict(con.execute("SELECT problem_id, split FROM problem_frameworks.problems").fetchall())
    assert stored == {"unset": problem_store.split_for("unset"), "fixed": "eval", "outside": None}


def test_an_invalid_split_blocks_export(database):
    _, con = database
    _add(con, "milp", "odd", "Generated text.", split="validation")

    with pytest.raises(ValueError, match="odd: invalid split 'validation'"):
        export_sft.build_export(con)


def test_missing_ground_truth_blocks_export(database):
    _, con = database
    _add(con, "milp", "incomplete", "Generated text.", split="train")
    con.execute("DELETE FROM problem_frameworks.instances WHERE instance_id = 'incomplete-0'")

    with pytest.raises(ValueError, match="incomplete generated ground truth"):
        export_sft.build_export(con)


def test_heldout_manifest_includes_teacher_failures_and_missing_answers(database):
    _, con = database
    _add(con, "milp", "failure", HELDOUT, split="eval", outcome="failed")
    _add(
        con,
        "cp",
        "pending",
        "Deliver drums by rail while meeting all transit windows.",
        split="eval",
        outcome="unverified",
    )

    rows, _ = export_sft.build_export(con)

    assert rows["val"] == []
    assert [row["problem_id"] for row in rows["heldout"]] == ["failure", "pending"]
    for row in rows["heldout"]:
        assert [message["role"] for message in row["prompt"]] == ["system", "user"]
        assert row["objective"] == "min_cost"
        assert row["constraints"] == []
        assert len(row["instances"]) == INSTANCES_PER_PROBLEM
        assert row["instances"][0]["true_optimum"] == 0


def test_missing_benchmark_blocks_export(database):
    _, con = database
    con.execute("DROP TABLE eval.reference")

    with pytest.raises(ValueError, match="missing.*reference"):
        export_sft.build_export(con)


def test_export_writes_complete_local_bundle(database, tmp_path):
    path, con = database
    _add(con, "milp", "heldout", HELDOUT, split="eval")
    _add(con, "milp", "train", "Allocate crates to delivery vans based on weight.", split="train")
    _add(con, "milp", "p13", "Route two trucks through five depots at the lowest fuel cost.", split="train")
    con.execute("CHECKPOINT")
    destination = tmp_path / "dataset"

    audit = export_sft.export_sft(path, destination)

    assert json.loads((destination / "train_sft.jsonl").read_text())["problem_id"] == "train"
    assert json.loads((destination / "eval_sft.jsonl").read_text())["problem_id"] == "p13"
    assert json.loads((destination / "heldout.jsonl").read_text())["problem_id"] == "heldout"
    assert (destination / "grpo.jsonl").read_text() == ""
    assert json.loads((destination / "audit.json").read_text()) == audit
    with pytest.raises(FileExistsError):
        export_sft.export_sft(path, destination)


def test_an_export_sft_bundle_packages_as_a_halo_dataset(database, tmp_path):
    path, con = database
    _add(con, "milp", "train", "Allocate crates to delivery vans based on weight.", split="train")
    _add(con, "milp", "p13", "Route two trucks through five depots at the lowest fuel cost.", split="train")
    con.execute("CHECKPOINT")
    export_sft.export_sft(path, tmp_path / "export")

    package_dataset(tmp_path / "export", tmp_path / "halo")

    assert load_from_disk(str(tmp_path / "halo")).num_rows == {"train": 1, "test": 1}


def test_empty_split_leaves_no_output(database, tmp_path):
    path, con = database
    _add(con, "milp", "train", "Allocate crates to delivery vans based on weight.", split="train")
    con.execute("CHECKPOINT")
    destination = tmp_path / "dataset"

    with pytest.raises(ValueError, match="both splits"):
        export_sft.export_sft(path, destination)

    assert not destination.exists()


def test_a_numbered_answer_replaces_only_the_generic_answers_of_its_problem_and_paradigm(database):
    _, con = database
    _add(con, "milp", "p0", "Allocate crates to delivery vans based on weight.", split="train")
    _add(con, "cp", "p0", "Allocate crates to delivery vans based on weight.", split="train", variant=1)
    _add(con, "milp", "p1", "Schedule nurses across hospital wards for the night shifts.", split="train")
    con.execute(
        "INSERT INTO problem_samples.numbered_descriptions (problem_id, data, true_optimum, setting, style, model, text)"
        " VALUES ('p0', '{}', 12, 'x', 'x', 'x', 'Van 0 carries 12 crates.')"
    )
    con.executemany(
        "INSERT INTO problem_samples.numbered_candidates (candidate_id, problem_id, paradigm, attempt, model, code, outcome)"
        " VALUES (?, 'p0', 'milp', ?, 'x', ?, ?)",
        [("a0", 0, "first", "failed"), ("a1", 1, "second", "passed")],
    )

    rows, audit = export_sft.build_export(con)

    numbered = [row for row in rows["train"] if row["numbers_in_text"]]
    assert [row["sample_id"] for row in numbered] == ["milp/p0/numbers"]
    assert numbered[0]["prompt"][1]["content"] == numbers_in_text_request("milp", "Van 0 carries 12 crates.")
    assert numbered[0]["prompt"][2]["content"] == "<PARADIGM>MILP</PARADIGM>\n<MODEL>second</MODEL>"
    assert audit["numbers_in_text_rows"] == {"train": 1, "val": 0}
    answered = [row["sample_id"] for split in ("train", "val") for row in rows[split]]
    assert sorted(answered) == ["cp/p0/1", "milp/p0/numbers", "milp/p1/0"]
    assert audit["generic_answers_replaced"] == {"milp": 1}


def test_balance_paradigms_caps_every_paradigm_at_the_smallest_count_and_is_stable():
    rows = [{"sample_id": f"cp/p{i}/0", "paradigm": "cp"} for i in range(5)]
    rows += [{"sample_id": f"milp/p{i}/numbers", "paradigm": "milp"} for i in range(2)]
    kept = export_sft.balance_paradigms(rows)
    assert sorted(row["paradigm"] for row in kept) == ["cp", "cp", "milp", "milp"]
    assert export_sft.balance_paradigms(list(reversed(rows))) == list(reversed(kept))


def test_verified_only_trains_on_answers_rewritten_from_a_verified_formulation(database):
    _, con = database
    _add(con, "milp", "p0", "Allocate crates to delivery vans based on weight.", split="train")
    _add(con, "milp", "p1", "Schedule nurses across hospital wards for the night shifts.", split="train")
    con.executemany(
        "INSERT INTO problem_samples.numbered_descriptions (problem_id, data, true_optimum, setting, style, model, text)"
        " VALUES (?, '{}', 12, 'x', 'x', 'x', ?)",
        [("p0", "Van 0 carries 12 crates."), ("p1", "Ward 0 needs 12 nurses.")],
    )
    con.executemany(
        "INSERT INTO problem_samples.numbered_candidates"
        " (candidate_id, problem_id, paradigm, attempt, model, code, outcome, based_on)"
        " VALUES (?, ?, 'milp', 0, 'x', 'answer', 'passed', ?)",
        [("a0", "p0", "milp/p0-0"), ("a1", "p1", None)],
    )

    rows, _ = export_sft.build_export(con, verified_only=True)

    assert [row["sample_id"] for row in rows["train"] + rows["val"]] == ["milp/p0/numbers"]


def test_verified_only_adds_each_verified_formulation_with_its_data_written_in_when_it_still_solves(database):
    _, con = database
    _add(con, "cp", "p0", "Allocate crates to delivery vans based on weight.", split="train")
    _add(con, "cp", "p1", "Schedule nurses across hospital wards for the night shifts.", split="train")
    _add(con, "milp", "p2", "Assign drivers to the morning delivery routes.", split="train")
    right = "def solve(data):\n    return {'status': 'optimal', 'objective': len(data), 'solution': None}"
    wrong = "def solve(data):\n    return {'status': 'optimal', 'objective': len(data) + 1, 'solution': None}"
    con.executemany(
        "INSERT INTO problem_samples.verified_formulations VALUES (?, ?, 'x', ?, 5)",
        [("p0", "cp", right), ("p1", "cp", wrong), ("p2", "milp", right)],
    )

    rows, audit = export_sft.build_export(con, verified_only=True)

    [row] = rows["train"] + rows["val"]
    assert row["sample_id"] == "cp/p0/data"
    assert row["prompt"][1]["content"] == numbers_in_text_request(
        "cp", "Allocate crates to delivery vans based on weight.\n\nValues:\n"
    )
    assert "def solve(question):\n    data = {}\n" in row["prompt"][2]["content"]
    assert audit["data_in_code_dropped"]["solve assigns a literal data = {...} dict"] == 1
    assert sum(audit["data_in_code_dropped"].values()) == 2
