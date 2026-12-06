"""True optimum of an instance: the MILP and CP reference models must agree, and brute force where it fits."""

from src.data.generate_problem_framework.problem_types import Result, Spec
from src.data.paradigms.brute_force import CAN_SOLVE
from src.data.paradigms.brute_force import SOLVERS as BRUTE_FORCE_SOLVERS
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import OPTIMAL


class ReferenceDisagreement(RuntimeError):
    pass


def _same(a: Result, b: Result) -> bool:
    return a.status == b.status and a.objective == b.objective


def solve_instance(family: str, data: dict, spec: Spec) -> Result:
    """The agreed exact result; raises ReferenceDisagreement when the reference models or brute force differ."""
    milp, cp = MILP_SOLVERS[family](data, spec), CP_SOLVERS[family](data, spec)
    if not _same(milp, cp):
        raise ReferenceDisagreement(f"{family}: MILP {milp.status}/{milp.objective} vs CP {cp.status}/{cp.objective}")
    if CAN_SOLVE[family](data):
        brute = BRUTE_FORCE_SOLVERS[family](data, spec)
        if not _same(milp, brute):
            raise ReferenceDisagreement(
                f"{family}: MILP {milp.status}/{milp.objective} vs brute force {brute.status}/{brute.objective}"
            )
    for result in (milp, cp):
        if result.status == OPTIMAL and CHECKERS[family](data, spec, result.solution) != result.objective:
            raise ReferenceDisagreement(f"{family}: a reference solution fails the checker")
    return milp
