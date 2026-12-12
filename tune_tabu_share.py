# Choose the Tabu Search budget share for each problem size by experiment.
#
# The tuning uses instances that are NOT used in experiment.py (no peeking at the test results):
#   15 and 30 customers : the Cb instances in dev/ (another benchmark set by the same authors)
#   50 and 100 customers: Ca instances with 2,3 and 6,4 depots/satellites (experiment.py uses only 3,5)
# Every share is tried with 4 seeds (100-103, different from the test seeds 0-7).
#
# Rule, fixed before running: per size, the hypervolume of every run is normalized per instance (over all
# runs on that instance) and averaged. The share with the highest mean HV wins; if a larger share is within
# 0.005 of the best mean, the largest such share is taken (more Tabu = faster run).
#
#   python tune_tabu_share.py            -> runs (resumable), prints the table, writes results/tuning.csv
import csv
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

import hybrid
from model import Problem, hypervolume

SHARES = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0]          # 0.0 = no Tabu Search (= DE)
SEEDS = [100, 101, 102, 103]
TUNING = {15: [f"dev/Cb{k}-{c},15.csv" for k in (1, 3, 5) for c in ("2,3", "6,4")],
          30: [f"dev/Cb{k}-{c},30.csv" for k in (1, 3, 5) for c in ("2,3", "6,4")],
          50: [f"data/Ca{k}-{c},50.csv" for k, c in ((1, "2,3"), (2, "6,4"), (3, "2,3"), (4, "6,4"), (5, "2,3"))],
          100: [f"data/Ca{k}-{c},100.csv" for k, c in ((1, "2,3"), (2, "6,4"), (3, "2,3"), (4, "6,4"), (5, "2,3"))]}
OUT = "results/tuning.pkl"


def job(args):
    path, share, seed = args
    p = Problem(path)
    t0 = time.time()
    archive = hybrid.run(p, budget=2000, hybrid=True, seed=seed, ls_ratio=share)
    return args, np.array([f for f, _ in archive]).reshape(-1, 2), time.time() - t0


def run_all():
    out = pickle.load(open(OUT, "rb")) if os.path.exists(OUT) else {}
    jobs = [(path, s, seed) for n in sorted(TUNING) for path in TUNING[n] for s in SHARES for seed in SEEDS
            if (path, s, seed) not in out]
    print(f"{len(jobs)} runs to do", flush=True)
    with Pool(2) as pool:
        for k, (key, F, sec) in enumerate(pool.imap_unordered(job, jobs), 1):
            out[key] = (F, sec)
            if k % 10 == 0 or k == len(jobs):
                pickle.dump(out, open(OUT, "wb"))
                print(f"{k}/{len(jobs)}", flush=True)
    return out


def analyse(out):
    rows, chosen = [], {}
    for n in sorted(TUNING):
        hv = {s: [] for s in SHARES}
        sec = {s: [] for s in SHARES}
        for path in TUNING[n]:
            fronts = [out[(path, s, seed)][0] for s in SHARES for seed in SEEDS]
            allF = np.vstack([F for F in fronts if len(F)])
            lo, hi = allF.min(axis=0), allF.max(axis=0)
            for s in SHARES:
                for seed in SEEDS:
                    F, t = out[(path, s, seed)]
                    hv[s].append(hypervolume((F - lo) / np.where(hi > lo, hi - lo, 1)) if len(F) else 0.0)
                    sec[s].append(t)
        mean = {s: float(np.mean(hv[s])) for s in SHARES}
        best = max(mean.values())
        chosen[n] = max(s for s in SHARES if mean[s] >= best - 0.005)
        for s in SHARES:
            rows.append({"customers": n, "tabu share": s, "mean HV": round(mean[s], 4),
                         "mean time (s)": round(float(np.mean(sec[s])), 2), "chosen": s == chosen[n]})
    with open("results/tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("chosen shares:", chosen)
    return chosen


if __name__ == "__main__":
    analyse(run_all() if "--analyse" not in sys.argv else pickle.load(open(OUT, "rb")))
