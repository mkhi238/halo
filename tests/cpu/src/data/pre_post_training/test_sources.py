import hashlib

import pytest
import yaml

from src.data.pre_post_training.sources import SOURCES_FILE, fetch, load_sources


def _source(tmp_path, body: bytes) -> dict:
    upstream = tmp_path / "upstream" / "rows.json"
    upstream.parent.mkdir(exist_ok=True)
    upstream.write_bytes(body)
    return {"url": upstream.as_uri(), "sha256": hashlib.sha256(body).hexdigest()}


def test_every_pinned_source_has_a_url_and_a_sha256():
    groups = yaml.safe_load(SOURCES_FILE.read_text())
    assert "eval" in groups
    for group in groups:
        for name, source in load_sources(group).items():
            assert source["url"].startswith("https://"), name
            assert len(source["sha256"]) == 64, name


def test_fetch_downloads_once_and_checks_the_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path / "root"))
    source = _source(tmp_path, b"[1, 2]")
    path = fetch("demo", source)
    assert path == tmp_path / "root" / "raw" / "demo" / "rows.json"
    assert path.read_bytes() == b"[1, 2]"
    (tmp_path / "upstream" / "rows.json").unlink()
    assert fetch("demo", source) == path


def test_fetch_refuses_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULATION_DATA_ROOT", str(tmp_path / "root"))
    source = {**_source(tmp_path, b"[1, 2]"), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="does not match"):
        fetch("demo", source)
    assert not (tmp_path / "root" / "raw" / "demo").exists()
    (tmp_path / "upstream" / "rows.json").unlink()
    good = _source(tmp_path, b"[3]")
    fetch("demo", good)
    (tmp_path / "root" / "raw" / "demo" / "rows.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        fetch("demo", good)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
