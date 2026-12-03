"""Registry of problem families by name."""

from src.data.families.assignment import AssignmentFamily
from src.data.families.base import FamilyBase
from src.data.families.knapsack import KnapsackFamily
from src.data.families.production_planning import ProductionPlanningFamily
from src.data.families.set_cover import SetCoverFamily

FAMILIES: dict[str, FamilyBase] = {
    family.name: family
    for family in (AssignmentFamily(), ProductionPlanningFamily(), KnapsackFamily(), SetCoverFamily())
}
