"""Demo on synthetic data. No credentials, no network. Runs in a few seconds.

    python examples/demo.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from judgeaudit import (cohen_kappa, flip_range, planted_structure_check, score_controls, wilson_ci)


def pct(x):
    return f"{100 * x:.1f}%"


print("1. Wilson intervals (toy numbers)")
for name, k, n in [("positive controls, judge said yes", 20, 24), ("hard negatives refused", 26, 73),
                   ("reader rejected judge-yes items", 7, 60)]:
    p, lo, hi = wilson_ci(k, n)
    print(f"   {name}: {k}/{n} = {pct(p)}  95% CI {pct(lo)}-{pct(hi)}")

print("\n2. Controls against thresholds fixed in advance")
r = score_controls(20, 24, {"method_wins_refused": (24, 24), "swapped_evidence_refused": (127, 127)})
print(f"   positive rate {pct(r['positive']['rate'])}: point estimate passes={r['positive']['pass']}, "
      f"lower bound clears 80%={r['positive']['lower_bound_clears']}")
print(f"   all thresholds pass={r['all_pass']}, all lower bounds clear={r['all_lower_bounds_clear']}")

print("\n3. Cohen's kappa: test-retest is not replication")
rnd = random.Random(3)
first = [rnd.choice("yyyyn") for _ in range(300)]
same_items_again = [x if rnd.random() < 0.94 else ("n" if x == "y" else "y") for x in first]
print(f"   same 300 items judged twice: kappa {cohen_kappa(first, same_items_again):.3f} (repeatability of one judge)")

print("\n4. Flip adjustment: what survives if some judge-yes items are false")
rnd = random.Random(11)
run1, run2 = [], []
for g in range(300):
    n_items = rnd.randint(3, 8)
    for i in range(n_items):
        verdict = "yes" if rnd.random() < 0.82 else "no"
        for run in (run1, run2):                      # both runs read the same items here
            run.append((f"g{g}", f"g{g}-i{i}", f"unit{g}-{i}", verdict))
runs = [run1, run2]
res = flip_range(runs, false_yes=7, checked=60, draws=100)
base = flip_range(runs, 0, 60, draws=1)["point"]["mean"]
print(f"   groups upheld at face value: {base:.0f} of 300")
print(f"   at the measured false-yes rate (7/60 = 11.7%): {res['point']['mean']:.0f}"
      f"  [{res['point']['p2.5']}-{res['point']['p97.5']}]")
print(f"   across the rate's 95% CI: {res['high_rate']['mean']:.0f} (worst) to {res['low_rate']['mean']:.0f} (best)")

print("\n5. Null validation on planted structure (truth: 60 planted labels span distinct labs)")
c = planted_structure_check()
b, rs = c["block"], c["row_shuffle"]
print(f"   real strong labels: {b['real']}")
print(f"   block-permutation null: mean {b['null_mean']:.1f}  p99 {b['p99']}  -> valid={c['block_pass']}")
print(f"   naive row-shuffle null: mean {rs['null_mean']:.1f}  p99 {rs['p99']}  -> valid={c['row_shuffle_pass']}")
print("   The naive null overstates chance, so 'real is below null' would be an artifact.")
