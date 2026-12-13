import duckdb
import pytest

from src.data.store import connect, data_root, open_read_only, transaction


def test_data_root_reads_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path / "root"))
    assert data_root() == tmp_path / "root"


def test_connect_creates_the_root_and_the_database(tmp_path, monkeypatch):
    root = tmp_path / "missing" / "root"
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(root))
    with connect() as con:
        con.execute("CREATE TABLE t AS SELECT 1 AS x")
    assert (root / "formulation.duckdb").is_file()
    with connect() as con:
        assert con.execute("SELECT x FROM t").fetchall() == [(1,)]


def test_open_read_only_reads_a_snapshot_and_leaves_the_database_unchanged(tmp_path):
    path = tmp_path / "formulation.duckdb"
    with duckdb.connect(str(path)) as writer:
        writer.execute("CREATE TABLE t AS SELECT 1 AS x")
    with open_read_only(path) as snapshot:
        assert snapshot.execute("SELECT x FROM t").fetchall() == [(1,)]
        snapshot.execute("INSERT INTO t VALUES (2)")
    with duckdb.connect(str(path), read_only=True) as reader:
        assert reader.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_a_transaction_keeps_every_write_or_none():
    con = duckdb.connect()
    con.execute("CREATE TABLE t (x INTEGER PRIMARY KEY)")
    with transaction(con):
        con.execute("INSERT INTO t VALUES (1)")
        con.execute("INSERT INTO t VALUES (2)")
    with pytest.raises(duckdb.ConstraintException), transaction(con):
        con.execute("INSERT INTO t VALUES (3)")
        con.execute("INSERT INTO t VALUES (1)")
    assert con.execute("SELECT x FROM t ORDER BY x").fetchall() == [(1,), (2,)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
