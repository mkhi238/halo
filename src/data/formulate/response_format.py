"""The prompt and response format for generated formulations."""

import re

LIBRARY_RULES = {
    "milp": "Write a MILP with numpy and scipy.optimize.milp (HiGHS) only; no other solver or modeling library.",
    "cp": "Write a constraint program with ortools.sat.python.cp_model (CP-SAT) only.",
    "maxsat": (
        "Write a weighted MaxSAT model with pysat only (pysat.formula.WCNF solved by pysat.examples.rc2.RC2; "
        "pysat.card or pysat.pb encodings when needed): hard clauses for the rules, weighted soft clauses for the "
        "objective."
    ),
}
INLINE_NUMBERS_TEXT = (
    "All numbers are in the statement. The function receives a dictionary with the key 'question' "
    "containing that statement"
)
SYSTEM_PROMPT = (
    "You are an expert in optimization modeling. Given a problem statement, you write a Python function "
    "`solve(data)` that builds an exact model of the problem in the requested paradigm, solves it, and returns "
    '{"status": "optimal" or "infeasible", "objective": the optimal objective value or None, '
    '"solution": the solution in the requested format or None}. '
    "Every rule in the statement is a hard constraint of the model; leave none out. "
    "Answer with <PARADIGM>NAME</PARADIGM> followed by <MODEL>the complete Python code</MODEL> and nothing else."
)
ANSWER_PATTERN = re.compile(r"<PARADIGM>\s*(\w+)\s*</PARADIGM>\s*<MODEL>(.*?)</MODEL>", re.DOTALL)


def format_answer(paradigm: str, code: str) -> str:
    """The answer text a formulation is trained on, in the form extract_code reads back."""
    return f"<PARADIGM>{paradigm.upper()}</PARADIGM>\n<MODEL>{code}</MODEL>"


def extract_code(text: str, paradigm: str) -> str | None:
    """The code of the answer, or None when the answer is malformed or names another paradigm."""
    match = ANSWER_PATTERN.search(text)
    if match is None or match.group(1).lower() != paradigm:
        return None
    return re.sub(r"^```\w*\n|```\s*$", "", match.group(2).strip()).strip()
