"""External files listed in sources.yaml: download and sha256 check."""

import hashlib
import urllib.request
from pathlib import Path

import yaml

from src.data.store import data_root

SOURCES_FILE = Path(__file__).with_name("sources.yaml")


def load_sources(group: str) -> dict[str, dict]:
    """The entries of one group of sources.yaml, keyed by name."""
    return yaml.safe_load(SOURCES_FILE.read_text())[group]


def _verify(name: str, body: bytes, expected: str) -> None:
    digest = hashlib.sha256(body).hexdigest()
    if digest != expected:
        raise ValueError(
            f"{name}: sha256 {digest} does not match sources.yaml ({expected}); the upstream file changed"
        )


def fetch(name: str, source: dict) -> Path:
    """Local copy of a source file under <data root>/raw/<name>/, downloaded on first use and checked by sha256."""
    path = data_root() / "raw" / name / source["url"].rsplit("/", 1)[-1]
    if path.exists():
        _verify(name, path.read_bytes(), source["sha256"])
        return path
    with urllib.request.urlopen(source["url"], timeout=60) as response:
        body = response.read()
    _verify(name, body, source["sha256"])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(body)
    partial.replace(path)
    return path
