"""Small statistics helpers: Wilson interval and Cohen's kappa."""
from __future__ import annotations

import math
from collections import Counter
from typing import Hashable, Sequence

Z95 = 1.959964


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float, float]:
    """Wilson score interval for k successes in n trials.

    Returns (point estimate, lower, upper). Use it instead of the normal
    approximation: it behaves for small n and for rates near 0 or 1.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa between two equal-length label sequences.

    Test-retest warning: if both sequences cover mostly the same items, a high
    kappa measures repeatability of one judge, not independent replication.
    """
    if len(a) != len(b):
        raise ValueError("sequences must have equal length")
    n = len(a)
    if n == 0:
        raise ValueError("empty input")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if expected >= 1:
        return 1.0
    return (observed - expected) / (1 - expected)
