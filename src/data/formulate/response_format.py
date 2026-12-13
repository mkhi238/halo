"""The prompt and response format for generated formulations."""

import ast
import json
import pprint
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
SFT_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "Answer with <PARADIGM>NAME</PARADIGM> followed by <MODEL>the complete Python code</MODEL> and nothing else.",
    "Answer with a short markdown formulation (**Variables**, **Objective**, **Constraints**), then "
    "<PARADIGM>NAME</PARADIGM> followed by <MODEL>the complete Python code</MODEL>.",
)
FORMULATION_HEADINGS = ("**Variables**", "**Objective**", "**Constraints**")
MIN_ANALYSIS_WORDS = 30
DATA_LITERAL_WIDTH = 100
QUESTION_ARGUMENT = "question"
ANSWER_PATTERN = re.compile(r"<PARADIGM>\s*(\w+)\s*</PARADIGM>\s*<MODEL>(.*?)</MODEL>", re.DOTALL)
LOWER_BOUND_NAMES = frozenset({"lower", "lb", "b_l", "lower_bounds"})
BOUND_LIST_NAMES = LOWER_BOUND_NAMES | frozenset({"upper", "ub", "b_u", "upper_bounds", "bounds"})
ROUNDING_CALLS = frozenset({"round", "int"})


def format_answer(paradigm: str, code: str) -> str:
    """The answer text a formulation is trained on, in the form extract_code reads back."""
    return f"<PARADIGM>{paradigm.upper()}</PARADIGM>\n<MODEL>{code}</MODEL>"


def _strip_fences(code: str) -> str:
    return re.sub(r"^```\w*\n|```\s*$", "", code.strip()).strip()


def extract_code(text: str, paradigm: str) -> str | None:
    """The code of the answer, or None when the answer is malformed or names another paradigm."""
    match = ANSWER_PATTERN.search(text)
    if match is None or match.group(1).lower() != paradigm:
        return None
    return _strip_fences(match.group(2))


def extract_any_code(text: str, allowed: tuple[str, ...] = ("milp", "cp")) -> tuple[str, str] | None:
    """Return `(paradigm, code)` for any allowed paradigm tag in `text`, or None when malformed."""
    match = ANSWER_PATTERN.search(text)
    if match is None:
        return None
    paradigm = match.group(1).lower()
    if paradigm not in allowed:
        return None
    return paradigm, _strip_fences(match.group(2))


def numbers_in_text_request(paradigm: str, description: str) -> str:
    """The request for a statement that carries its own numbers, worded as the public benchmarks are asked."""
    return (
        f"{description}\n\nRequested paradigm: {paradigm.upper()}. {LIBRARY_RULES[paradigm]}\n"
        f"{INLINE_NUMBERS_TEXT}. Return the solution as None."
    )


def paradigm_agnostic_request(description: str, target_paradigm: str | None = None) -> str:
    """Request allowing reasoning in any paradigm; if target_paradigm is None, model chooses MILP or CP freely."""
    if target_paradigm is None:
        return (
            f"{description}\n\nChoose whichever optimization paradigm fits this problem best: "
            f"MILP ({LIBRARY_RULES['milp']}) or CP ({LIBRARY_RULES['cp']}). "
            f"Tag your answer with <PARADIGM>MILP</PARADIGM> or <PARADIGM>CP</PARADIGM>.\n"
            f"{INLINE_NUMBERS_TEXT}. Return the solution as None."
        )
    return (
        f"{description}\n\nYou may reason and analyze the problem in any paradigm (e.g., CP, logical constraints, "
        f"or MILP), then translate your final implementation into the requested paradigm.\n"
        f"Requested paradigm: {target_paradigm.upper()}. {LIBRARY_RULES[target_paradigm]}\n"
        f"{INLINE_NUMBERS_TEXT}. Return the solution as None."
    )


def _solve_function(tree: ast.Module) -> ast.FunctionDef | None:
    return next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"), None)


def _line_starts(code: str) -> list[int]:
    """The byte offset at which each line of the code starts, as ast's col_offset counts."""
    lines = code.encode().splitlines(keepends=True)
    return [sum(map(len, lines[:index])) for index in range(len(lines))]


def numbers_in_text_flaw(code: str) -> str | None:
    """Why an answer to a numbers-in-text request breaks its form, or None: solve opens with a written analysis,
    types the numbers in itself and never reads its argument."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f"syntax error: {error.msg}"
    solve = _solve_function(tree)
    if solve is None or len(solve.args.args) != 1:
        return "no solve(data) function"
    if len((ast.get_docstring(solve) or "").split()) < MIN_ANALYSIS_WORDS:
        return f"solve does not open with an analysis docstring of at least {MIN_ANALYSIS_WORDS} words"
    argument = solve.args.args[0].arg
    if any(isinstance(n, ast.Name) and n.id == argument for n in ast.walk(solve)):
        return f"solve reads or reassigns its argument {argument!r}; the numbers belong in the code"
    nodes = list(ast.walk(tree))
    modules = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module for n in nodes if isinstance(n, ast.ImportFrom)}
    if "re" in modules:
        return "the code parses text with re"
    return None


def _is_positive_inf(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "inf":
        return isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy", "math")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value.strip().lower() in ("inf", "+inf", "infinity", "+infinity")
    return False


def _is_np_array_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute) and node.func.attr == "array":
        return isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy")
    return isinstance(node.func, ast.Name) and node.func.id == "array"


def _bound_elements(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.List | ast.Tuple):
        return list(node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _bound_elements(node.left) + _bound_elements(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _bound_elements(node.left) + _bound_elements(node.right)
    return []


def _wraps_rounding_call(node: ast.AST) -> bool:
    while isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        node = node.operand
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ROUNDING_CALLS:
            return True
        if node.func.id in ("float", "abs") and len(node.args) == 1:
            return _wraps_rounding_call(node.args[0])
    return False


def _references_fun(node: ast.AST) -> bool:
    return any(isinstance(child, ast.Attribute) and child.attr == "fun" for child in ast.walk(node))


def _is_call(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name and bool(node.args)


def _rounded_value(node: ast.AST) -> ast.expr | None:
    if _is_call(node, "int") and _is_call(node.args[0], "round"):
        return node.args[0].args[0]
    return node.args[0] if _is_call(node, "round") else None


def unround(code: str) -> str:
    """Report the objective as the solver gives it: round(x) on it becomes float(x); the rest of the text is kept."""
    tree = ast.parse(code)
    in_objective = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "objective"
        for child in ast.walk(value)
    }
    starts = _line_starts(code)
    spans: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        value = _rounded_value(node)
        if value is None:
            continue
        if not _references_fun(value) and id(node) not in in_objective:
            continue
        start = starts[node.lineno - 1] + node.col_offset
        end = starts[node.end_lineno - 1] + node.end_col_offset
        if any(begin <= start and end <= stop for begin, stop, _ in spans):
            continue
        text = ast.get_source_segment(code, value)
        spans.append((start, end, text if _is_call(value, "float") else f"float({text})"))
    source = code.encode()
    for start, end, text in sorted(spans, reverse=True):
        source = source[:start] + text.encode() + source[end:]
    return source.decode()


def _bound_list_flaw(expr: ast.AST, check_positive_inf: bool) -> str | None:
    if check_positive_inf and _is_positive_inf(expr):
        return "positive np.inf in lower bound (missing minus sign)"
    for element in _bound_elements(expr):
        if check_positive_inf and _is_positive_inf(element):
            return "positive np.inf in lower bound list (missing minus sign)"
        if _is_np_array_call(element):
            return "np.array() nested inside a bound list"
    return None


def _bound_arguments(call: ast.Call) -> list[tuple[ast.AST, bool]]:
    """The bound expressions a LinearConstraint or Bounds call passes, each with whether it is a lower bound."""
    callee = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", None)
    if callee == "LinearConstraint":
        lower = call.args[1] if len(call.args) >= 2 else None
        upper = call.args[2] if len(call.args) >= 3 else None
        for kw in call.keywords:
            if kw.arg == "lb":
                lower = kw.value
            elif kw.arg == "ub":
                upper = kw.value
        return [(expr, is_lower) for expr, is_lower in ((lower, True), (upper, False)) if expr is not None]
    if callee == "Bounds":
        positional = [(arg, index == 0) for index, arg in enumerate(call.args[:2])]
        return positional + [(kw.value, kw.arg == "lb") for kw in call.keywords if kw.arg in ("lb", "ub")]
    return []


def milp_code_flaw(code: str) -> str | None:
    """Why MILP candidate code has a known hygiene or scipy.optimize.milp flaw, or None when clean."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f"syntax error: {error.msg}"
    solve = _solve_function(tree)
    for stmt in solve.body if solve is not None else []:
        if not isinstance(stmt, ast.Assign | ast.AnnAssign) or not isinstance(stmt.value, ast.Dict):
            continue
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        if any(isinstance(t, ast.Name) and t.id == "data" for t in targets):
            return "solve assigns a literal data = {...} dict"
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ROUNDING_CALLS
            and any(_references_fun(arg) for arg in node.args)
        ):
            return f"objective rounded with {node.func.id}() on .fun"
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value == "objective" and _wraps_rounding_call(value):
                    return 'returned "objective" is wrapped in round() or int()'
        bounds = []
        if isinstance(node, ast.Assign):
            names = {t.id.lower() for t in node.targets if isinstance(t, ast.Name)}
            if names & BOUND_LIST_NAMES:
                bounds = [(node.value, bool(names & LOWER_BOUND_NAMES))]
        elif isinstance(node, ast.Call):
            bounds = _bound_arguments(node)
        for expr, lower in bounds:
            flaw = _bound_list_flaw(expr, check_positive_inf=lower)
            if flaw is not None:
                return flaw
    return None


def without_solution(code: str) -> str:
    """The code with every returned "solution" entry written as None; raises ValueError when it has none."""
    starts = _line_starts(code)
    found = sorted(
        (starts[value.lineno - 1] + value.col_offset, starts[value.end_lineno - 1] + value.end_col_offset)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "solution"
    )
    if not found:
        raise ValueError('the code returns no "solution" entry')
    # A span nested in another vanishes with it; replacing it first would leave the outer offsets stale.
    spans = [
        span for index, span in enumerate(found) if not any(s <= span[0] and span[1] <= e for s, e in found[:index])
    ]
    text = code.encode()
    for start, end in reversed(spans):
        text = text[:start] + b"None" + text[end:]
    return text.decode()


def stated_numbers(description: str, data: dict) -> str:
    """The description followed by every value of its data, one line per key, so the statement carries its numbers."""
    values = "\n".join(f"- `{key}` = {json.dumps(value)}" for key, value in data.items())
    return f"{description}\n\nValues:\n{values}"


def with_data_literal(code: str, data: dict) -> str:
    """The formulation with solve's data written in as a literal dict and its argument renamed and unused, so it
    answers a numbers-in-text request; raises ValueError when solve's layout does not allow that rewrite."""
    tree = ast.parse(code)
    solve = _solve_function(tree)
    if solve is None or len(solve.args.args) != 1:
        raise ValueError("no solve(data) function")
    if any(isinstance(n, ast.Name) and n.id == QUESTION_ARGUMENT for n in ast.walk(tree)):
        raise ValueError(f"the code already uses the name {QUESTION_ARGUMENT!r}")
    argument = solve.args.args[0].arg
    lines = code.splitlines()
    header = solve.lineno - 1
    renamed = re.sub(rf"\(\s*{argument}\s*\)", f"({QUESTION_ARGUMENT})", lines[header], count=1)
    first = solve.body[0]
    if renamed == lines[header] or first.lineno == solve.lineno:
        raise ValueError("solve's header or first statement is not on a line of its own")
    has_docstring = ast.get_docstring(solve) is not None
    at = first.end_lineno if has_docstring else first.lineno - 1
    indent = re.match(r"\s*", lines[first.lineno - 1]).group()
    prefix = f"{argument} = "
    literal = pprint.pformat(data, width=DATA_LITERAL_WIDTH - len(indent) - len(prefix), sort_dicts=False)
    assignment = f"{indent}{prefix}" + literal.replace("\n", "\n" + indent + " " * len(prefix))
    return "\n".join([*lines[:header], renamed, *lines[header + 1 : at], assignment, *lines[at:]])
