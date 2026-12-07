"""Rewrite one verified SFT row so its instance's numbers sit in the question and in the code."""

import ast
import json

from src.data.formulate.response_format import INLINE_NUMBERS_TEXT, LIBRARY_RULES, extract_code, format_answer
from src.data.generate_problem_framework.family_catalog import FAMILIES
from src.data.generate_problem_framework.problem_types import Instance


def _value_lines(name: str, value: object, indent: str) -> list[str]:
    if isinstance(value, dict):
        lines = [f"{indent}- `{name}`:"]
        for key, item in value.items():
            lines += _value_lines(key, item, indent + "  ")
        return lines
    if isinstance(value, list) and value and all(isinstance(item, list) for item in value):
        rows = [f"{indent}  - row {index}: {json.dumps(item)}" for index, item in enumerate(value)]
        return [f"{indent}- `{name}`:", *rows]
    return [f"{indent}- `{name}`: {json.dumps(value)}"]


def render_values(data: dict) -> str:
    """Every value of one instance as a statement section, keyed by the names the story uses."""
    return "\n".join(["### Values", *(line for key, value in data.items() for line in _value_lines(key, value, ""))])


def inline_code(code: str, data: dict) -> str:
    """Make `solve` assign the instance's numbers to its argument before anything else, keeping the code's layout."""
    solve = next(
        (node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == "solve"), None
    )
    if solve is None or not solve.args.args:
        raise ValueError("code has no solve(data) function")
    first = solve.body[0]
    if first.lineno == solve.lineno:
        raise ValueError("solve body shares the def line")
    pad = " " * first.col_offset
    literal = [
        f"{pad}{solve.args.args[0].arg} = {{",
        *(f"{pad}    {k!r}: {v!r}," for k, v in data.items()),
        f"{pad}}}",
    ]
    lines = code.splitlines()
    return "\n".join([*lines[: first.lineno - 1], *literal, *lines[first.lineno - 1 :]])


def inline_row(row: dict, instance: Instance) -> dict:
    """The same verified example with one instance's numbers in the question and in the code."""
    system, user, answer = row["prompt"]
    description, found, _ = user["content"].partition("\n\nRequested paradigm:")
    code = extract_code(answer["content"], row["paradigm"])
    if not found or code is None:
        raise ValueError(f"{row['sample_id']}: not a generated formulation row")
    request = (
        f"{description}\n\n{render_values(instance.data)}\n\n"
        f"Requested paradigm: {row['paradigm'].upper()}. {LIBRARY_RULES[row['paradigm']]}\n"
        f"{INLINE_NUMBERS_TEXT}; {FAMILIES[row['family']].solution_text}."
    )
    return {
        **row,
        "prompt": [
            system,
            {"role": "user", "content": request},
            {"role": "assistant", "content": format_answer(row["paradigm"], inline_code(code, instance.data))},
        ],
    }
