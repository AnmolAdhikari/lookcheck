from __future__ import annotations

import numpy as np
from scipy import stats


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return float(c - h), float(c + h)


def binom_greater(k: int, n: int, p0: float) -> float:
    """P(X >= k), X ~ Binomial(n, p0)."""
    if n == 0:
        return 1.0
    return float(stats.binom.sf(k - 1, n, p0))


def mcnemar_less(a_correct: np.ndarray, b_correct: np.ndarray) -> float:
    """One-sided exact McNemar: is condition b correct less often than a on the same images?"""
    b01 = int(np.sum(a_correct & ~b_correct))  # right before, wrong after
    b10 = int(np.sum(~a_correct & b_correct))
    n = b01 + b10
    if n == 0:
        return 1.0
    return float(stats.binom.sf(b01 - 1, n, 0.5))


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
