import duckdb

from src.eval.benchmark_overlap import DescriptionIndex
from src.eval.export_overlap import audit_split, load_benchmark_tables

BENCHMARK = (
    "A regional hospital must assign five nurses to the weekend shifts across its three wards. Every ward needs "
    "one qualified nurse on each shift, no nurse may work two consecutive shifts, and each nurse has a list of "
    "shifts they cannot take. The hospital pays a different hourly rate for each nurse and wants the cheapest roster."
)
UNRELATED = "Pack picnic supplies into a small bag without exceeding its weight limit, choosing the most useful items."


def _row(sample_id, question):
    return {
        "sample_id": sample_id,
        "prompt": [
            {"role": "system", "content": "You write a MILP."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": "x"},
        ],
    }


def _index():
    index = DescriptionIndex()
    index.add(BENCHMARK, "bench-001")
    index.add(UNRELATED, "bench-002")
    return index


def test_a_benchmark_copied_into_the_user_prompt_is_reported():
    result = audit_split(_index(), [_row("s1", BENCHMARK), _row("s2", "Schedule three trucks over two days.")])
    assert result["matches"] == [{"sample_id": "s1", "benchmarks": ["bench-001"]}]


def test_a_benchmark_buried_in_a_long_prompt_shows_full_containment_without_a_jaccard_match():
    wrapper = " ".join(f"Rule {i}: every variable must respect its bounds and its integrality." for i in range(40))
    result = audit_split(_index(), [_row("s1", wrapper + " " + BENCHMARK)])
    assert result["matches"] == []
    assert result["closest"][0] == {"share": 1.0, "sample_id": "s1", "benchmark": "bench-001"}


def test_the_system_prompt_is_not_checked():
    row = _row("s1", "Schedule three trucks over two days.")
    row["prompt"][0]["content"] = BENCHMARK
    result = audit_split(_index(), [row])
    assert result["matches"] == []
    assert result["closest"][0]["share"] == 0.0


def test_every_eval_table_row_is_indexed():
    con = duckdb.connect()
    con.execute("CREATE SCHEMA eval")
    con.execute("CREATE TABLE eval.a (problem_id VARCHAR, description VARCHAR)")
    con.execute("CREATE TABLE eval.b (problem_id VARCHAR, description VARCHAR)")
    con.execute("INSERT INTO eval.a VALUES ('a-1', ?)", [BENCHMARK])
    con.execute("INSERT INTO eval.b VALUES ('b-1', ?)", [UNRELATED])
    index = DescriptionIndex()
    assert load_benchmark_tables(index, con) == 2
    assert index.find(UNRELATED) == {"b-1"}
