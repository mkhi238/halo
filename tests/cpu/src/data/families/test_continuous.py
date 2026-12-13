import json

import duckdb
import numpy as np
import pytest

from src.data.generate_numbers import NUMBER_MODULES
from src.data.generate_numbers.generate_numbers import generate_problem
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance, Result, Spec, same_objective
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.ground_truth import solve_instance
from src.data.paradigms.lp import SOLVERS as LP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import INFEASIBLE, OPTIMAL
from src.data.problem_frameworks.problem_store import ensure_problem_frameworks, get_instances

PRODUCT_MIX = {
    "n_products": 2,
    "n_resources": 1,
    "usage": [[1.0, 2.0]],
    "capacity": [10.5],
    "profit": [3.0, 4.0],
    "ratios": [[1, 0, 0.5]],
}


def test_ratio_constraint_gives_the_hand_computed_fractional_optimum():
    result = solve_instance("product_mix", PRODUCT_MIX, Spec("max_profit", ("ratio",)))

    assert result.status == OPTIMAL
    assert result.objective == pytest.approx(26.25)
    assert result.solution["make"] == pytest.approx([5.25, 2.625])


def test_checker_rejects_a_broken_ratio_and_a_rounded_solution():
    spec = Spec("max_profit", ("ratio",))

    assert CHECKERS["product_mix"](PRODUCT_MIX, spec, {"make": [10.5, 0.0]}) is None
    assert CHECKERS["product_mix"](PRODUCT_MIX, spec, {"make": [5, 3]}) is None
    assert CHECKERS["product_mix"](PRODUCT_MIX, spec, {"make": [5.25, 2.625]}) == pytest.approx(26.25)
    assert CHECKERS["product_mix"](PRODUCT_MIX, spec, {"make": [True, 1.0]}) is None


def test_blending_and_shipping_match_hand_computed_optima():
    blend = {
        "n_ingredients": 2,
        "n_qualities": 1,
        "batch": 10.0,
        "cost": [1.0, 3.0],
        "content": [[10.0], [50.0]],
        "min_content": [25.0],
    }
    shipping = {"n_sources": 2, "n_sinks": 1, "supply": [4.5, 10.0], "demand": [7.0], "cost": [[1.0], [2.5]]}

    assert solve_instance("blending", blend, Spec("min_cost", ())).objective == pytest.approx(17.5)
    assert solve_instance("bulk_shipping", shipping, Spec("min_cost", ())).objective == pytest.approx(10.75)
    assert solve_instance("bulk_shipping", {**shipping, "demand": [20.0]}, Spec("min_cost", ())).status == INFEASIBLE


@pytest.mark.parametrize("family", sorted(LP_SOLVERS))
def test_generated_instances_agree_across_references_and_are_mostly_fractional(family):
    rng = np.random.default_rng(3)
    instances = [i for _ in range(6) for i in generate_problem(rng, FAMILIES[family]).instances]
    optima = [i.result.objective for i in instances if i.result.status == OPTIMAL]
    fractional = [value for value in optima if abs(value - round(value)) > 1e-6]

    assert FAMILIES[family].paradigms == ("milp",)
    assert len(fractional) > len(optima) / 2


def test_objective_comparison_allows_round_off_only():
    assert same_objective(79.99999999, 80)
    assert not same_objective(134, 134.5)
    assert same_objective(None, None) and not same_objective(None, 0)


def test_an_integer_optimum_column_is_widened_so_fractions_survive():
    con = duckdb.connect()
    con.execute("CREATE SCHEMA problem_frameworks")
    con.execute(
        "CREATE TABLE problem_frameworks.instances (instance_id VARCHAR PRIMARY KEY, problem_id VARCHAR,"
        " data JSON, status VARCHAR, true_optimum BIGINT, reference_solution JSON)"
    )
    con.execute("INSERT INTO problem_frameworks.instances VALUES ('a-i0', 'a', '{}', 'optimal', 49, NULL)")

    ensure_problem_frameworks(con)
    con.execute(
        "INSERT INTO problem_frameworks.instances VALUES ('b-i0', 'b', ?, 'optimal', 26.25, NULL)", [json.dumps({})]
    )

    assert get_instances(con, "a") == (Instance({}, Result("optimal", 49.0, None)),)
    assert get_instances(con, "b")[0].result.objective == 26.25


@pytest.mark.parametrize("family", sorted(LP_SOLVERS))
def test_every_feasible_draw_is_feasible_with_all_constraints_on(family):
    numbers, info = NUMBER_MODULES[family], FAMILIES[family]
    rng = np.random.default_rng(11)
    for draw in range(600):
        spec = Spec(info.objectives[draw % len(info.objectives)], info.constraints)
        data = numbers.sample(rng, spec, numbers.sample_size(rng, draw % 2 == 0), True)
        assert MILP_SOLVERS[family](data, spec).status == OPTIMAL, data
