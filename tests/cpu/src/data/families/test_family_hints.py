import json
from pathlib import Path

import pytest

from src.data.generate_problem_framework.family_catalog import CATALOG_FILE, FAMILIES

HINTS = json.loads(Path(CATALOG_FILE).with_name("family_hints.json").read_text())


def test_every_family_has_a_concept_and_one_hint_per_paradigm_it_offers():
    assert set(HINTS) == set(FAMILIES)
    for name, info in FAMILIES.items():
        assert set(HINTS[name]) == {"concept", *info.paradigms}, name
        assert all(text.strip() for text in HINTS[name].values()), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
