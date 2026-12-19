# Comparison with the article's Table 6 (15- and 30-customer instances): the DSDE solutions printed in the article
# vs what our DSDE port (dsde.py) and our DE (hybrid.py, hybrid=False) find in 12 runs each.
# Both sides are rounded to 1 decimal, as in the article. A paper point counts as "reached" if one of our
# solutions is at least as good in both objectives.
#
# Uses the runs saved by experiment.py (results/fronts.pkl), so run experiment.py first.
# Output: results/table6_comparison.csv
#
# Usage:  python replicate_table6.py

import os
import pickle

import numpy as np

RUNS = 12
TABLE6 = {   # article, Table 6, column ND_solutions_DSDE: [f1, f2]
    "Ca1-2,3,15": [[25.9, 1.6], [29.3, 1.6]],
    "Ca1-3,5,15": [[29.3, 1.6], [32.7, 1.5]],
    "Ca1-6,4,15": [[29.3, 1.5], [25.9, 1.6]],
    "Ca2-2,3,15": [[32.7, 1.8], [36.0, 1.7]],
    "Ca2-3,5,15": [[32.7, 2.0], [29.3, 2.1]],
    "Ca2-6,4,15": [[25.9, 1.7]],
    "Ca3-2,3,15": [[29.3, 1.7], [32.7, 1.7]],
    "Ca3-3,5,15": [[22.6, 1.7], [29.3, 1.5], [25.9, 1.6]],
    "Ca3-6,4,15": [[25.9, 1.9], [32.7, 1.5], [29.3, 1.6]],
    "Ca4-2,3,15": [[29.3, 2.0], [32.7, 1.7]],
    "Ca4-3,5,15": [[25.9, 1.8], [32.7, 1.5], [29.3, 1.5]],
    "Ca4-6,4,15": [[25.9, 1.5], [29.3, 1.2], [32.7, 1.2]],
    "Ca5-2,3,15": [[32.7, 1.7], [29.3, 1.8], [25.9, 2.0]],
    "Ca5-3,5,15": [[25.9, 1.9], [29.3, 1.7]],
    "Ca5-6,4,15": [[25.9, 1.4], [29.3, 1.3], [32.7, 1.3]],
    "Ca1-2,3,30": [[39.4, 2.4], [42.7, 2.4], [36.0, 2.6], [32.7, 2.9]],
    "Ca1-3,5,30": [[42.7, 2.5], [39.4, 2.5], [46.1, 2.4], [36.0, 2.8]],
    "Ca1-6,4,30": [[42.7, 2.4], [36.0, 2.7], [39.4, 2.5]],
    "Ca2-2,3,30": [[39.4, 2.5], [42.7, 2.4], [36.0, 2.7], [46.1, 2.4]],
    "Ca2-3,5,30": [[36.0, 2.8], [42.7, 2.4], [39.4, 2.5]],
    "Ca2-6,4,30": [[39.4, 2.5], [36.0, 2.8], [46.1, 2.5]],
    "Ca3-2,3,30": [[36.0, 2.8], [39.4, 2.6]],
    "Ca3-3,5,30": [[39.4, 2.8], [36.0, 3.0], [32.7, 3.4], [46.1, 2.7], [42.7, 2.7]],
    "Ca3-6,4,30": [[39.4, 2.6], [46.1, 2.3], [42.7, 2.5], [36.0, 2.8]],
    "Ca4-2,3,30": [[42.7, 2.4], [39.4, 2.4], [36.0, 2.7]],
    "Ca4-3,5,30": [[42.7, 2.5], [32.7, 3.0], [39.4, 2.5], [36.0, 2.6]],
    "Ca4-6,4,30": [[32.7, 2.5], [39.4, 2.3], [36.0, 2.4]],
    "Ca5-2,3,30": [[39.4, 2.8], [42.7, 2.7], [36.0, 3.0]],
    "Ca5-3,5,30": [[42.7, 2.5], [46.1, 2.4], [36.0, 3.0], [39.4, 2.7]],
    "Ca5-6,4,30": [[32.7, 2.6], [39.4, 2.3], [36.0, 2.4], [46.1, 2.3]],
}


def combined(out, name, alg):
    F = [out[(name, alg, s)][0] for s in range(RUNS) if len(out[(name, alg, s)][0])]
    if not F:
        return np.empty((0, 2))
    U = np.unique(np.round(np.vstack(F), 1), axis=0)
    return U[[not any(np.all(v <= u) and np.any(v < u) for v in U) for u in U]]


if __name__ == "__main__":
    out = pickle.load(open("results/fronts.pkl", "rb"))
    rows = []
    total = {15: 0, 30: 0}
    reached = {(a, n): 0 for a in ("DSDE", "DE", "DE-TS") for n in (15, 30)}
    for name, paper in TABLE6.items():
        n = int(name.split(",")[-1])
        total[n] += len(paper)
        row = [name, "; ".join(f"[{a},{b}]" for a, b in paper)]
        for alg in ("DSDE", "DE", "DE-TS"):
            ours = combined(out, name, alg)
            hit = sum(any(np.all(o <= np.array(pp) + 1e-9) for o in ours) for pp in paper)
            reached[(alg, n)] += hit
            row += ["; ".join(f"[{a:.1f},{b:.1f}]" for a, b in ours), f"{hit}/{len(paper)}"]
        rows.append(row)
    with open("results/table6_comparison.csv", "w") as f:
        f.write("instance,article_DSDE,our_DSDE_port,reached_by_DSDE_port,our_DE,reached_by_DE,"
                "our_DE-TS,reached_by_DE-TS\n")
        for r in rows:
            f.write(",".join(f'"{v}"' for v in r) + "\n")
    print("Article Table 6 points reached or beaten (12 runs, values rounded to 1 decimal)")
    print(f"{'n':>4} {'DSDE port':>12} {'our DE':>12} {'our DE-TS':>12}")
    for n in (15, 30):
        print(f"{n:>4}" + "".join(f"{reached[(a, n)]:>9}/{total[n]:<3}" for a in ("DSDE", "DE", "DE-TS")))
