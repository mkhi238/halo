import duckdb

from src.data.pre_post_training.migrate_schemas import migrate

OLD_TABLES = """
    CREATE SCHEMA {p};
    CREATE TABLE {p}.problems (problem_id VARCHAR, family VARCHAR, objective VARCHAR, constraints JSON, source VARCHAR, split VARCHAR);
    CREATE TABLE {p}.instances (instance_id VARCHAR, problem_id VARCHAR, data JSON, status VARCHAR, true_optimum BIGINT, reference_solution JSON);
    CREATE TABLE {p}.descriptions (problem_id VARCHAR, variant INTEGER, setting VARCHAR, style VARCHAR, model VARCHAR, text VARCHAR, tokens_in INTEGER, tokens_out INTEGER, cost_usd DOUBLE);
    CREATE TABLE {p}.candidates (candidate_id VARCHAR, problem_id VARCHAR, variant INTEGER, attempt INTEGER, model VARCHAR, code VARCHAR, outcome VARCHAR, failure_reason VARCHAR, tokens_in INTEGER, tokens_out INTEGER, cost_usd DOUBLE);
"""


def _old(con, paradigm, problem_id, optimum, text, split="train"):
    con.execute(
        f"INSERT INTO {paradigm}.problems VALUES (?, 'knapsack', 'max_value', '[]', 'generated', ?)",
        [problem_id, split],
    )
    con.execute(
        f"INSERT INTO {paradigm}.instances VALUES (?, ?, '{{}}', 'optimal', ?, '{{}}')",
        [f"{problem_id}-i0", problem_id, optimum],
    )
    con.execute(f"INSERT INTO {paradigm}.descriptions VALUES (?, 0, 's', 's', 'm', ?, 1, 1, 0.5)", [problem_id, text])
    con.execute(
        f"INSERT INTO {paradigm}.candidates VALUES (?, ?, 0, 0, 'm', 'code', 'passed', NULL, 1, 1, 0.25)",
        [f"{problem_id}-v0-a0", problem_id],
    )


def _database():
    con = duckdb.connect()
    for paradigm in ("milp", "cp"):
        con.execute(OLD_TABLES.format(p=paradigm))
    return con


def test_a_problem_shared_by_two_paradigms_is_stored_once_with_a_candidate_per_paradigm():
    con = _database()
    _old(con, "milp", "knapsack-s1-00000", 5, "same story")
    _old(con, "cp", "knapsack-s1-00000", 5, "same story")

    counts = migrate(con)

    assert counts["problem_frameworks.problems"] == 1 and counts["problem_frameworks.instances"] == 1
    assert counts["problem_samples.descriptions"] == 1 and counts["renamed_problems"] == 0
    assert con.execute(
        "SELECT candidate_id, paradigm, variant FROM problem_samples.candidates ORDER BY candidate_id"
    ).fetchall() == [("cp/knapsack-s1-00000-v0-a0", "cp", 0), ("milp/knapsack-s1-00000-v0-a0", "milp", 0)]
    assert con.execute("SELECT family_id FROM problem_frameworks.problems").fetchone() == ("ikp",)


def test_different_wording_gets_the_next_variant_and_its_candidate_follows():
    con = _database()
    _old(con, "milp", "knapsack-s1-00000", 5, "first story")
    _old(con, "cp", "knapsack-s1-00000", 5, "another story")

    migrate(con)

    assert con.execute("SELECT variant, text FROM problem_samples.descriptions ORDER BY variant").fetchall() == [
        (0, "first story"),
        (1, "another story"),
    ]
    assert con.execute("SELECT variant FROM problem_samples.candidates WHERE paradigm = 'cp'").fetchall() == [(1,)]


def test_the_same_id_with_different_numbers_is_renamed_not_merged():
    con = _database()
    _old(con, "milp", "knapsack-s1-00000", 5, "story")
    _old(con, "cp", "knapsack-s1-00000", 6, "story")

    counts = migrate(con)

    assert counts["renamed_problems"] == 1 and counts["problem_frameworks.problems"] == 2
    assert con.execute("SELECT problem_id FROM problem_samples.candidates WHERE paradigm = 'cp'").fetchall() == [
        ("knapsack-s1-00000-cp",)
    ]
