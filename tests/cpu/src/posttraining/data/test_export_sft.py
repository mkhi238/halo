import json

import duckdb
import pytest

from src.data.generate_numbers.generate_numbers import INSTANCES_PER_PROBLEM
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks
from src.data.problem_samples.sample_store import ensure_problem_samples
from src.eval import benchmark_overlap
from src.posttraining.data import export_sft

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
    first = [export_sft.split_for(problem_id) for problem_id in ids]

    assert first == [export_sft.split_for(problem_id) for problem_id in ids]
    shares = {split: first.count(split) / len(ids) for split in export_sft.SPLITS}
    assert shares["eval"] == pytest.approx(export_sft.EVAL_PERCENT / 100, abs=0.03)
    assert shares["grpo"] == pytest.approx(export_sft.GRPO_PERCENT / 100, abs=0.03)


def test_assign_splits_fills_only_missing_generated_problems(database):
    _, con = database
    _add(con, "milp", "unset", "Allocate crates to delivery vans based on weight.")
    _add(con, "milp", "fixed", "Pack picnic supplies into a small bag.", split="eval")
    _add(con, "cp", "outside", "Outside data row.", source="optmath_train")

    assert export_sft.assign_splits(con) == 1

    stored = dict(con.execute("SELECT problem_id, split FROM problem_frameworks.problems").fetchall())
    assert stored == {"unset": export_sft.split_for("unset"), "fixed": "eval", "outside": None}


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


def test_empty_split_leaves_no_output(database, tmp_path):
    path, con = database
    _add(con, "milp", "train", "Allocate crates to delivery vans based on weight.", split="train")
    con.execute("CHECKPOINT")
    destination = tmp_path / "dataset"

    with pytest.raises(ValueError, match="both splits"):
        export_sft.export_sft(path, destination)

    assert not destination.exists()
