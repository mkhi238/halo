import json

from src.eval.dev_test import half_of, report, tally


def test_halves_are_stable_and_about_equal():
    ids = [f"nl4opt-{index:03d}" for index in range(2000)]
    halves = [half_of(problem_id) for problem_id in ids]

    assert halves == [half_of(problem_id) for problem_id in ids]
    assert 0.45 < halves.count("dev") / len(halves) < 0.55


def test_tally_counts_only_passes_per_benchmark_and_half(tmp_path):
    dev = next(f"p{i}" for i in range(50) if half_of(f"p{i}") == "dev")
    test = next(f"p{i}" for i in range(50) if half_of(f"p{i}") == "test")
    rows = [
        {"problem_id": dev, "source": "nl4opt", "outcome": "passed"},
        {"problem_id": test, "source": "nl4opt", "outcome": "unverified"},
    ]
    path = tmp_path / "model-a" / "milp-results.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    assert tally(rows)[("total", "dev")] == (1, 1) and tally(rows)[("nl4opt", "test")] == (0, 1)
    assert report([path]).splitlines()[-1] == "| total | 1/1 | 0/1 |"
