"""The problem families as data: objectives, constraints, wording and data fields, read from families.json."""

import json
from dataclasses import dataclass
from pathlib import Path

CATALOG_FILE = Path(__file__).with_name("families.json")


@dataclass(frozen=True)
class FamilyInfo:
    name: str
    family_id: str
    weight: float
    takes_choice_constraints: bool
    paradigms: tuple[str, ...]
    objective_text: dict[str, str]
    maximized: frozenset[str]
    constraint_text: dict[str, str]
    settings: tuple[str, ...]
    field_text: dict[str, str]
    choice_text: str
    solution_text: str

    @property
    def objectives(self) -> tuple[str, ...]:
        return tuple(self.objective_text)

    @property
    def constraints(self) -> tuple[str, ...]:
        return (*self.constraint_text, *SHARED_TEXT) if self.takes_choice_constraints else tuple(self.constraint_text)


def load_catalog(path: Path = CATALOG_FILE) -> tuple[dict[str, FamilyInfo], dict[str, str]]:
    """The families by name and the text of the choice constraints every family can take."""
    raw = json.loads(path.read_text())
    families = {
        name: FamilyInfo(
            name=name,
            family_id=entry["family_id"],
            weight=entry["weight"],
            takes_choice_constraints=entry["takes_choice_constraints"],
            paradigms=tuple(entry["paradigms"]),
            objective_text=entry["objectives"],
            maximized=frozenset(entry["maximized"]),
            constraint_text=entry["constraints"],
            settings=tuple(entry["settings"]),
            field_text=entry["field_text"],
            choice_text=entry["choice_text"],
            solution_text=entry["solution_text"],
        )
        for name, entry in raw["families"].items()
    }
    return families, raw["shared_constraints"]


FAMILIES, SHARED_TEXT = load_catalog()


def is_better(family: str, objective: str, a: int, b: int) -> bool:
    """Whether objective value a beats b under the objective's sense."""
    return a > b if objective in FAMILIES[family].maximized else a < b
