"""Stable identities for paradigm-specific samples and shared problem groups."""


def sample_id(paradigm: str, problem_id: str, variant: int | str) -> str:
    return f"{paradigm}/{problem_id}/{variant}"
