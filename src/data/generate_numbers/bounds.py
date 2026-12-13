"""Rounding of generated bounds that keeps the planted solution feasible."""

import math


def round_down(value: float) -> float:
    """Two decimals, never above the value: for a lower bound or a coefficient on the smaller side."""
    return math.floor(value * 100) / 100
