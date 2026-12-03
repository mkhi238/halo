"""Registry of problem families by name."""

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import FamilyBase

FAMILIES: dict[str, FamilyBase] = {family.name: family for family in (AssignmentFamily(),)}
