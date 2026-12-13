"""True optimum of an instance: two reference models (MILP and CP, or MILP and LP) and brute force must agree."""

from src.data.generate_problem_framework.problem_types import Result, Spec, same_objective
from src.data.paradigms.brute_force import CAN_SOLVE
from src.data.paradigms.brute_force import SOLVERS as BRUTE_FORCE_SOLVERS
from src.data.paradigms.checker import CHECKERS
from src.data.paradigms.cp import SOLVERS as CP_SOLVERS
from src.data.paradigms.lp import SOLVERS as LP_SOLVERS
from src.data.paradigms.milp import SOLVERS as MILP_SOLVERS
from src.data.paradigms.solver_status import OPTIMAL


class ReferenceDisagreement(RuntimeError):
    pass


def _same(a: Result, b: Result) -> bool:
    return a.status == b.status and same_objective(a.objective, b.objective)


def solve_instance(family: str, data: dict, spec: Spec) -> Result:
    """The agreed exact result; raises ReferenceDisagreement when the reference models or brute force differ."""
    second_name, second_solvers = ("LP", LP_SOLVERS) if family in LP_SOLVERS else ("CP", CP_SOLVERS)
    milp, second = MILP_SOLVERS[family](data, spec), second_solvers[family](data, spec)
    if not _same(milp, second):
        raise ReferenceDisagreement(
            f"{family}: MILP {milp.status}/{milp.objective} vs {second_name} {second.status}/{second.objective}"
        )
    if family in CAN_SOLVE and CAN_SOLVE[family](data):
        brute = BRUTE_FORCE_SOLVERS[family](data, spec)
        if not _same(milp, brute):
            raise ReferenceDisagreement(
                f"{family}: MILP {milp.status}/{milp.objective} vs brute force {brute.status}/{brute.objective}"
            )
    for result in (milp, second):
        if result.status == OPTIMAL and not same_objective(
            CHECKERS[family](data, spec, result.solution), result.objective
        ):
            raise ReferenceDisagreement(f"{family}: a reference solution fails the checker")
    return milp
