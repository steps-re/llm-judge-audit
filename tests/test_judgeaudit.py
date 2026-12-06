import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from judgeaudit import (block_permutation_null, block_shuffle, cohen_kappa, flip_adjust, flip_range,
                        planted_structure_check, score_controls, strong_count, surviving_groups, to_blocks,
                        wilson_ci)
import random


def test_wilson_known_answer():
    p, lo, hi = wilson_ci(20, 24)
    assert p == pytest.approx(0.8333, abs=1e-3)
    assert lo == pytest.approx(0.641, abs=2e-3)
    assert hi == pytest.approx(0.933, abs=2e-3)


def test_wilson_more_known_and_edges():
    _, lo, hi = wilson_ci(26, 73)
    assert (lo, hi) == (pytest.approx(0.256, abs=2e-3), pytest.approx(0.471, abs=2e-3))
    _, lo, hi = wilson_ci(0, 10)
    assert lo == 0 or lo == pytest.approx(0, abs=1e-12)
    assert 0 < hi < 0.4
    with pytest.raises(ValueError):
        wilson_ci(5, 0)


def test_kappa():
    assert cohen_kappa(list("yynn"), list("ynnn")) == pytest.approx(0.5)
    assert cohen_kappa(list("yn"), list("yn")) == 1.0
    assert cohen_kappa(list("yyyy"), list("yyyy")) == 1.0
    assert cohen_kappa(list("yn" * 50), list("ny" * 50)) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 2])


def test_score_controls_flags_weak_lower_bound():
    r = score_controls(20, 24, {"mw": (24, 24)})
    assert r["positive"]["pass"] and not r["positive"]["lower_bound_clears"]
    assert r["all_pass"] and not r["all_lower_bounds_clear"]
    bad = score_controls(12, 24, {"mw": (24, 24)})
    assert not bad["positive"]["pass"] and not bad["all_pass"]
    bad = score_controls(24, 24, {"mw": (20, 24)})
    assert not bad["all_pass"]


def _toy_runs():
    run = []
    for g in range(20):
        for i in range(5):
            run.append((f"g{g}", f"g{g}i{i}", f"u{g}{i}", "yes"))
    return [run, list(run)]


def test_surviving_groups_and_flip_zero_and_one():
    runs = _toy_runs()
    assert surviving_groups(runs) == 20
    assert flip_adjust(runs, 0.0, draws=10)["mean"] == 20
    assert flip_adjust(runs, 1.0, draws=10)["mean"] == 0


def test_flip_monotone_and_range_order():
    runs = _toy_runs()
    a = flip_adjust(runs, 0.1, draws=60)["mean"]
    b = flip_adjust(runs, 0.4, draws=60)["mean"]
    assert b < a < 20
    r = flip_range(runs, 7, 60, draws=60)
    assert r["high_rate"]["mean"] <= r["point"]["mean"] <= r["low_rate"]["mean"]


def test_flip_needs_independent_units():
    # all yes items share one unit: never upheld
    run = [("g", f"i{i}", "same", "yes") for i in range(5)]
    assert surviving_groups([run]) == 0


def test_block_shuffle_preserves_marginals():
    pairs = [(f"u{u}", f"l{(u * 7 + k) % 40}") for u in range(60) for k in range(3)] + [("u1", "l1")] * 2
    blocks = to_blocks(pairs)
    nb, left = block_shuffle(blocks, random.Random(1))
    assert left == 0
    from collections import Counter
    assert Counter(b[2] for b in blocks) == Counter(b[2] for b in nb)       # m profile
    assert Counter(b[0] for b in blocks) == Counter(b[0] for b in nb)       # units untouched
    rows = lambda bl: Counter({l: sum(b[2] for b in bl if b[1] == l) for l in {b[1] for b in bl}})
    # label row frequency is preserved as a multiset
    assert sorted(rows(blocks).values()) == sorted(rows(nb).values())
    assert len({(b[0], b[1]) for b in nb}) == len(nb)                        # no duplicate blocks


def test_strong_count_basic():
    pairs = [("a", "x"), ("b", "x"), ("c", "x"), ("a", "y"), ("b", "y")]
    assert strong_count(pairs) == 1
    assert strong_count(pairs, independence=lambda us: 1) == 0


def test_planted_structure_check_passes_block_fails_naive():
    c = planted_structure_check(draws=30, row_draws=6)
    assert c["block_pass"] is True
    assert c["row_shuffle_pass"] is False
    assert c["row_shuffle"]["null_mean"] > 1.5 * c["block"]["real"]


def test_block_null_ceiling_on_unstructured_data():
    # With unit counts preserved the strong count cannot move: the stated limit of this null.
    rnd = random.Random(5)
    pairs = [(f"u{rnd.randrange(200)}", f"l{rnd.randrange(50)}") for _ in range(600)]
    r = block_permutation_null(pairs, draws=15, seed=2)
    assert r["real"] == pytest.approx(r["null_mean"], abs=1.5)
