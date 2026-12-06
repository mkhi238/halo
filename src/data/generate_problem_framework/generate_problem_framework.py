"""Problem frameworks: a family, an objective and some constraints, with no numbers yet."""

import numpy as np

from src.data.generate_problem_framework.family_catalog import FAMILIES, FamilyInfo
from src.data.generate_problem_framework.problem_types import Spec

CONSTRAINT_COUNT_WEIGHTS = {1: 0.1, 2: 0.3, 3: 0.3, 4: 0.2, 5: 0.1}


def sample_family(rng: np.random.Generator) -> FamilyInfo:
    """A family drawn with the weights in families.json."""
    families = list(FAMILIES.values())
    weights = np.array([family.weight for family in families], dtype=float)
    return families[int(rng.choice(len(families), p=weights / weights.sum()))]


def sample_spec(rng: np.random.Generator, family: FamilyInfo) -> Spec:
    """One objective, uniform over the family's objectives, and 1-5 constraints picked at random, weighted towards 2-4."""
    counts, weights = zip(*CONSTRAINT_COUNT_WEIGHTS.items(), strict=True)
    count = int(rng.choice(counts, p=weights))
    picked = rng.choice(len(family.constraints), size=min(count, len(family.constraints)), replace=False)
    objective = family.objectives[int(rng.integers(0, len(family.objectives)))]
    return Spec(objective, tuple(family.constraints[i] for i in sorted(picked)))
