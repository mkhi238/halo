import pytest

from src.data.store import connect, data_root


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
