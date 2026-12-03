"""True optimum of an instance: the MILP and CP reference models must agree, and brute force where it fits."""

from src.data.families.base import OPTIMAL, FamilyBase, Result


class ReferenceDisagreement(RuntimeError):
    pass


def _same(a: Result, b: Result) -> bool:
    return a.status == b.status and a.objective == b.objective


def solve_instance(family: FamilyBase, data: dict, constraints: tuple[str, ...]) -> Result:
    """The agreed exact result; raises ReferenceDisagreement when the reference models or brute force differ."""
    milp, cp = family.solve_milp(data, constraints), family.solve_cp(data, constraints)
    if not _same(milp, cp):
        raise ReferenceDisagreement(
            f"{family.name}: MILP {milp.status}/{milp.objective} vs CP {cp.status}/{cp.objective}"
        )
    if family.can_brute_force(data):
        brute = family.solve_brute_force(data, constraints)
        if not _same(milp, brute):
            raise ReferenceDisagreement(
                f"{family.name}: MILP {milp.status}/{milp.objective} vs brute force {brute.status}/{brute.objective}"
            )
    for result in (milp, cp):
        if result.status == OPTIMAL and family.check(data, constraints, result.solution) != result.objective:
            raise ReferenceDisagreement(f"{family.name}: a reference solution fails the checker")
    return milp
