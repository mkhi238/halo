"""Reference solvers per paradigm: exact optimum, brute force, checker."""

from typing import Literal, get_args

Paradigm = Literal["milp", "cp", "maxsat"]
PARADIGMS = get_args(Paradigm)
