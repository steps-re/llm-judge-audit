"""Score a judge on positive and negative controls against preset thresholds."""
from __future__ import annotations

from .stats import wilson_ci


def score_controls(
    positive_yes: int,
    positive_n: int,
    refusals: dict[str, tuple[int, int]],
    positive_min: float = 0.80,
    refusal_min: float = 0.90,
) -> dict:
    """Check a judge against thresholds you fixed before the first call.

    positive_yes / positive_n: items that should get "yes" and did.
    refusals: name -> (items correctly refused, items), one entry per negative
    control family (for example swapped evidence, method-wins).

    A pass on the point estimate can still hide a weak lower bound, so each
    check reports whether the Wilson lower bound also clears the threshold.
    """
    out: dict = {}
    p, lo, hi = wilson_ci(positive_yes, positive_n)
    out["positive"] = {"rate": p, "ci95": (lo, hi), "n": positive_n, "threshold": positive_min,
                       "pass": p >= positive_min, "lower_bound_clears": lo >= positive_min}
    for name, (ok, n) in refusals.items():
        p, lo, hi = wilson_ci(ok, n)
        out[name] = {"rate": p, "ci95": (lo, hi), "n": n, "threshold": refusal_min,
                     "pass": p >= refusal_min, "lower_bound_clears": lo >= refusal_min}
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    out["all_lower_bounds_clear"] = all(v["lower_bound_clears"] for v in out.values() if isinstance(v, dict))
    return out
