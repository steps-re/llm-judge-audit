"""Propagate a measured false-yes rate into a group-level headline count."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable, Sequence

from .stats import wilson_ci

# One judged item: (group, item_id, unit, verdict). `unit` is the independence
# unit (for example an advisor lineage). `verdict` is "yes", "no" or "unclear".
Item = tuple[str, str, str, str]


def _upheld(items: Iterable[tuple[str, str]], min_units: int, min_yes_share: float) -> bool:
    yes_units = {u for u, v in items if v == "yes"}
    decidable = sum(1 for _, v in items if v in ("yes", "no"))
    n_yes = sum(1 for _, v in items if v == "yes")
    return len(yes_units) >= min_units and decidable > 0 and n_yes / decidable >= min_yes_share


def surviving_groups(runs: Sequence[Sequence[Item]], false_yes: set[str] | None = None,
                     min_units: int = 3, min_yes_share: float = 0.6) -> int:
    """Count groups upheld in every run, after turning `false_yes` item ids into "no"."""
    false_yes = false_yes or set()
    per_run = []
    for run in runs:
        g: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for group, item_id, unit, verdict in run:
            if verdict == "yes" and item_id in false_yes:
                verdict = "no"
            g[group].append((unit, verdict))
        per_run.append({k for k, v in g.items() if _upheld(v, min_units, min_yes_share)})
    return len(set.intersection(*per_run)) if per_run else 0


def flip_adjust(runs: Sequence[Sequence[Item]], false_yes_rate: float, draws: int = 200,
                seed: int = 0, min_units: int = 3, min_yes_share: float = 0.6) -> dict:
    """Expected surviving groups if a share of judge-yes items are really false.

    Each judge-yes item id is flipped to "no" with probability `false_yes_rate`.
    The same item id is flipped in every run, because a sentence the judge got
    wrong once is the same sentence in the next run. Assumes false yeses fall at
    random across groups. If they cluster in a few groups, true losses are larger.
    """
    yes_ids = sorted({i for run in runs for _, i, _, v in run if v == "yes"})
    counts = []
    for t in range(draws):
        rnd = random.Random(seed * 1_000_003 + t)
        flipped = {i for i in yes_ids if rnd.random() < false_yes_rate}
        counts.append(surviving_groups(runs, flipped, min_units, min_yes_share))
    counts.sort()
    lo_i, hi_i = int(0.025 * draws), min(draws - 1, int(0.975 * draws))
    return {"rate": false_yes_rate, "mean": sum(counts) / draws, "p2.5": counts[lo_i], "p97.5": counts[hi_i]}


def flip_range(runs: Sequence[Sequence[Item]], false_yes: int, checked: int, **kw) -> dict:
    """Survivors at the measured false-yes rate and at both ends of its Wilson interval.

    false_yes / checked: how many of the reader-checked judge-yes items the
    reader rejected. The returned dict has keys "point", "low_rate" (fewer false
    yeses, more survivors) and "high_rate" (fewer survivors).
    """
    p, lo, hi = wilson_ci(false_yes, checked)
    return {"point": flip_adjust(runs, p, **kw), "low_rate": flip_adjust(runs, lo, **kw),
            "high_rate": flip_adjust(runs, hi, **kw)}
