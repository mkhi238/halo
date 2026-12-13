import numpy as np

from src.data.generate_numbers.discriminating_instances import caught_versions
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec
from src.data.paradigms.milp import SOLVERS
from src.data.paradigms.milp_rows import Mutation, Rows, mutated, recording_rules

MIN_COST = Spec("min_cost", ())


def _two_rules() -> Rows:
    rows = Rows(2)
    for i in range(2):
        rows.add({i: 1}, 1, np.inf)
    rows.add({0: 1, 1: 1}, -np.inf, 3)
    return rows


def test_each_wrong_version_changes_only_its_rule():
    with recording_rules() as seen:
        _two_rules()
    cover, cap = sorted(seen)
    assert seen == {cover: 2, cap: 1}
    expected = {
        Mutation(cover, "drop"): ([-np.inf], [3]),
        Mutation(cover, "drop_one", 1): ([1, -np.inf], [np.inf, 3]),
        Mutation(cover, "tighten"): ([1, 1, -np.inf], [1, 1, 3]),
        Mutation(cap, "tighten"): ([1, 1, 3], [np.inf, np.inf, 3]),
        Mutation(cap, "shift"): ([1, 1, -np.inf], [np.inf, np.inf, 4]),
    }
    for mutation, (lows, highs) in expected.items():
        with mutated(mutation):
            rows = _two_rules()
        assert (rows.lows, rows.highs) == (lows, highs), mutation


def _instance(data: dict) -> Instance:
    return Instance(data, SOLVERS["set_cover"](data, MIN_COST))


def test_covering_exactly_once_is_caught_only_where_the_optimum_covers_twice():
    exact = _instance({"n_elements": 3, "n_sets": 3, "members": [[0, 1], [2], [1, 2]], "cost": [3, 1, 9]})
    overlap = _instance({"n_elements": 3, "n_sets": 2, "members": [[0, 1], [1, 2]], "cost": [1, 1]})
    rng = np.random.default_rng(0)
    assert "tighten" not in {kind for _, kind in caught_versions("set_cover", MIN_COST, exact, rng)}
    assert "tighten" in {kind for _, kind in caught_versions("set_cover", MIN_COST, overlap, rng)}


def test_a_wrong_tsp_model_without_a_full_tour_still_counts_as_a_different_result():
    data = {"n_cities": 3, "cost": [[0, 1, 1], [1, 0, 5], [5, 5, 0]]}
    instance = Instance(data, SOLVERS["tsp"](data, MIN_COST))
    assert "drop" in {kind for _, kind in caught_versions("tsp", MIN_COST, instance, np.random.default_rng(0))}


def test_an_instance_whose_reference_solve_times_out_catches_nothing(monkeypatch):
    def timed_out(data, spec):
        raise TimeoutError("time limit")

    monkeypatch.setitem(SOLVERS, "knapsack", timed_out)
    instance = Instance({}, Result("optimal", 1, None))
    assert caught_versions("knapsack", Spec("max_value", ()), instance, np.random.default_rng(0)) == frozenset()
