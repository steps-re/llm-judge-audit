"""Block-permutation null for "this label shows up in many independent units".

Why blocks: a unit (a thesis) often has several rows with the same label. If you
shuffle labels over rows, those repeats scatter across many units and the null
sees far more labels with 3+ units than the real data can. Shuffling whole
(unit, label, m) blocks, where m is the repeat count, keeps each unit's block
profile and each label's row frequency and unit count.

Limit: because each label's unit count is kept, the number of labels with 3+
units is fixed. This null can test only how independent the units are, never
whether a label is more popular than chance. That needs win/loss denominators.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Callable, Hashable, Sequence

Pair = tuple[Hashable, Hashable]  # (unit, label), one per row


def to_blocks(pairs: Sequence[Pair]) -> list[list]:
    """Collapse rows to [unit, label, m] blocks."""
    return [[u, l, m] for (u, l), m in Counter(pairs).items()]


def block_shuffle(blocks: Sequence[Sequence], rnd: random.Random, max_iter: int = 200_000) -> tuple[list[list], int]:
    """One draw: permute labels over blocks with equal m, then repair duplicate
    (unit, label) blocks by swaps inside the same m class.

    Returns (shuffled blocks, number of duplicates left unrepaired).
    """
    by_m: dict[int, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by_m[b[2]].append(i)
    labels = [b[1] for b in blocks]
    for idx in by_m.values():
        shuffled = [labels[i] for i in idx]
        rnd.shuffle(shuffled)
        for i, l in zip(idx, shuffled):
            labels[i] = l
    units = [b[0] for b in blocks]
    have: dict[Hashable, Counter] = defaultdict(Counter)
    for u, l in zip(units, labels):
        have[u][l] += 1
    dup = [i for i in range(len(blocks)) if have[units[i]][labels[i]] > 1]
    it = 0
    while dup and it < max_iter:
        it += 1
        i = dup.pop()
        if have[units[i]][labels[i]] <= 1:
            continue
        pool = by_m[blocks[i][2]]
        j = pool[rnd.randrange(len(pool))]
        a, b = labels[i], labels[j]
        if a == b or have[units[i]][b] or have[units[j]][a]:
            dup.append(i)
            continue
        have[units[i]][a] -= 1
        have[units[j]][b] -= 1
        labels[i], labels[j] = b, a
        have[units[i]][b] += 1
        have[units[j]][a] += 1
    left = sum(1 for u in have for c in have[u].values() if c > 1)
    return [[units[i], labels[i], blocks[i][2]] for i in range(len(blocks))], left


def row_shuffle(pairs: Sequence[Pair], rnd: random.Random) -> list[Pair]:
    """The naive null: permute labels over rows. Invalid when units repeat labels."""
    labels = [l for _, l in pairs]
    rnd.shuffle(labels)
    return [(u, l) for (u, _), l in zip(pairs, labels)]


def strong_count(pairs_or_blocks: Sequence, min_units: int = 3,
                 independence: Callable[[list], int] | None = None,
                 is_generic: Callable[[Hashable], bool] = lambda label: False) -> int:
    """Number of labels seen in `min_units`+ distinct units (and, if given,
    `min_units`+ independent units under `independence(list_of_units)`)."""
    units: dict[Hashable, set] = defaultdict(set)
    for r in pairs_or_blocks:
        units[r[1]].add(r[0])
    n = 0
    for label, us in units.items():
        if len(us) >= min_units and not is_generic(label):
            if (independence(list(us)) if independence else len(us)) >= min_units:
                n += 1
    return n


def _summ(real: float, draws: Sequence[float]) -> dict:
    s = sorted(draws)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    mean = sum(s) / len(s)
    sd = (sum((x - mean) ** 2 for x in s) / max(len(s) - 1, 1)) ** 0.5
    return {"real": real, "null_mean": mean, "null_sd": sd, "p2.5": q(0.025), "p97.5": q(0.975), "p99": q(0.99),
            "frac_null_ge_real": sum(x >= real for x in s) / len(s)}


def block_permutation_null(pairs: Sequence[Pair], draws: int = 200, seed: int = 0, **count_kw) -> dict:
    """Real strong count vs the block-permutation null (summary of `draws` draws)."""
    blocks = to_blocks(pairs)
    real = strong_count(blocks, **count_kw)
    vals = []
    for t in range(draws):
        nb, _ = block_shuffle(blocks, random.Random(seed + t))
        vals.append(strong_count(nb, **count_kw))
    return _summ(real, vals)


def row_shuffle_null(pairs: Sequence[Pair], draws: int = 20, seed: int = 0, **count_kw) -> dict:
    real = strong_count(pairs, **count_kw)
    vals = [strong_count(row_shuffle(pairs, random.Random(seed + t)), **count_kw) for t in range(draws)]
    return _summ(real, vals)


def planted_structure_check(n_labs: int = 10, per_lab: int = 100, n_background: int = 800, n_planted: int = 60,
                            draws: int = 40, row_draws: int = 10, seed: int = 1) -> dict:
    """Validate a null on synthetic data where the true answer is known.

    Units sit in labs. Background labels land on random units with Zipf-like
    popularity and repeats. Planted labels land on 3-4 units from different labs.
    Independence means distinct labs. A valid null must put its mean below the
    real count and the real count above the null's 99th percentile. Run this
    before you trust the null on real data.
    """
    rnd = random.Random(seed)
    units = [f"t{i}" for i in range(n_labs * per_lab)]
    lab_of = {u: i // per_lab for i, u in enumerate(units)}
    pairs: list[Pair] = []
    for j in range(n_background):
        n = max(1, int(60 / (1 + j) ** 0.7))
        for u in rnd.sample(units, min(n, len(units))):
            pairs += [(u, f"bg{j}")] * rnd.choice((1, 1, 1, 2, 3))
    for j in range(n_planted):
        for lab in rnd.sample(range(n_labs), rnd.choice((3, 3, 4))):
            pairs += [(f"t{lab * per_lab + rnd.randrange(per_lab)}", f"pl{j}")] * rnd.choice((1, 2))
    indep = lambda us: len({lab_of[u] for u in us})
    block = block_permutation_null(pairs, draws, seed=500, independence=indep)
    naive = row_shuffle_null(pairs, row_draws, seed=900, independence=indep)
    return {"block": block, "row_shuffle": naive,
            "block_pass": block["null_mean"] < block["real"] and block["real"] > block["p99"],
            "row_shuffle_pass": naive["null_mean"] < naive["real"] and naive["real"] > naive["p99"]}
