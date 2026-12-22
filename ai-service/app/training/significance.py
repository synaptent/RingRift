"""Lightweight statistical helpers for promotion gates.

These functions are used by curriculum and tier-gating code to avoid
promoting candidates on noisy, small-sample win rates.
"""

from __future__ import annotations

import math
from statistics import NormalDist


def _z_for_confidence(confidence: float) -> float:
    """Return two-sided normal z-score for a confidence level.

    Uses the standard library so callers can request arbitrary confidence
    levels without adding SciPy as a dependency.
    """
    try:
        c = float(confidence)
    except (TypeError, ValueError):
        c = 0.95

    if math.isnan(c):
        c = 0.95

    if c <= 0.0:
        return 0.0

    # Clamp extreme values to avoid infinities from inv_cdf.
    if c >= 1.0:
        c = 0.999999

    # Two-sided interval: tail area is (1 - c) / 2.
    p = 0.5 + c / 2.0
    return float(NormalDist().inv_cdf(p))


def wilson_score_interval(
    wins: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return Wilson score confidence interval for a binomial win rate.

    Args:
        wins: Number of wins.
        total: Total trials.
        confidence: Confidence level (e.g. 0.95).

    Returns:
        (lower_bound, upper_bound) as floats in [0, 1].
    """
    if isinstance(total, bool) or not math.isfinite(float(total)):
        raise ValueError("total must be a finite count")
    if total <= 0:
        return (0.0, 0.0)

    if isinstance(wins, bool) or not math.isfinite(float(wins)) or wins < 0 or wins > total:
        raise ValueError(f"wins must be in [0, {total}], got {wins}")

    z = _z_for_confidence(confidence)

    p_hat = wins / float(total)
    n = float(total)

    denominator = 1.0 + (z ** 2) / n
    center = (p_hat + (z ** 2) / (2.0 * n)) / denominator
    variance_term = max(0.0, (p_hat * (1.0 - p_hat) / n) + (z ** 2) / (4.0 * n ** 2))
    spread = (z / denominator) * math.sqrt(variance_term)

    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)
    return (round(lower, 4), round(upper, 4))


def wilson_lower_bound(
    wins: int,
    total: int,
    confidence: float = 0.95,
) -> float:
    """Convenience wrapper returning only the Wilson lower bound."""
    lower, _ = wilson_score_interval(wins, total, confidence=confidence)
    return lower
