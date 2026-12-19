# Experiment on the article's benchmark instances, with the article's settings:
# population 20, 2000 evaluations, 12 independent runs per instance (seeds 0..11), as in the article.
#
#   DE     : our DSDE-inspired Differential Evolution            (hybrid.py, hybrid=False)
#   DE-TS  : our DE + Pareto Tabu Search, the proposed method    (hybrid.py, hybrid=True)
#   DSDE   : the article's algorithm, ported from the authors' code, for comparison (dsde.py)
#
# Statistics as in the article: Wilcoxon rank-sum test (0.05) per instance on the hypervolume (HV).
#
# Output (results/): fronts.pkl (every final front + time), runs.csv, instances.csv, summary.csv,
#                    pareto_<instance>.png (one example plot per size)
#
# Usage:  python experiment.py            run what is missing in results/fronts.pkl, then analyse
#         python experiment.py --analyse  only recompute tables and plots from results/fronts.pkl

import os
import pickle
import sys
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ranksums

from model import Problem, hypervolume
import hybrid
import dsde

RUNS = 12
BUDGET = 2000
CONFIGS = ["2,3", "3,5", "6,4"]
INSTANCES = ([f"Ca{k}-{c},15" for k in range(1, 6) for c in CONFIGS] +     # all 15 small instances
             [f"Ca{k}-{c},30" for k in range(1, 6) for c in CONFIGS] +     # all 15 medium instances
             [f"Ca{k}-3,5,50" for k in range(1, 6)] +                      # 5 large instances
             [f"Ca{k}-3,5,100" for k in range(1, 6)])                      # 5 very large instances
ALGORITHMS = ["DE", "DE-TS", "DSDE"]
COLORS = {"DE": "tab:green", "DE-TS": "tab:blue", "DSDE": "tab:red"}
FRONTS = "results/fronts.pkl"


def solve(p, alg, seed):
    if alg == "DE":
        return hybrid.run(p, budget=BUDGET, hybrid=False, seed=seed)
    if alg == "DE-TS":
        return hybrid.run(p, budget=BUDGET, hybrid=True, seed=seed)
    return dsde.run(p, budget=BUDGET, seed=seed)


def one_run(job):
    name, alg, seed = job
    p = Problem(f"data/{name}.csv")
    t0 = time.time()
    archive = solve(p, alg, seed)
    F = np.array([f for f, _ in archive]) if archive else np.empty((0, 2))
    return name, alg, seed, F, time.time() - t0


def nd(F):
    return F[[i for i in range(len(F)) if not any(np.all(F[j] <= F[i]) and np.any(F[j] < F[i])
                                                  for j in range(len(F)))]]


def run_all():
    """Runs every (instance, algorithm, seed) not yet in results/fronts.pkl; saves after each 20 runs."""
    out = pickle.load(open(FRONTS, "rb")) if os.path.exists(FRONTS) else {}
    jobs = [(n, a, s) for n in INSTANCES for a in ALGORITHMS for s in range(RUNS) if (n, a, s) not in out]
    jobs.sort(key=lambda j: -int(j[0].split(",")[-1]))           # large instances first
    print(f"{len(jobs)} runs to do", flush=True)
    with Pool(os.cpu_count()) as pool:
        for k, (n, a, s, F, sec) in enumerate(pool.imap_unordered(one_run, jobs), 1):
            out[(n, a, s)] = (F, sec)
            if k % 20 == 0 or k == len(jobs):
                pickle.dump(out, open(FRONTS, "wb"))
                print(f"{k}/{len(jobs)} runs done", flush=True)
    return out


def verdict(hv, a, b):
    """+ : a significantly better than b, - : worse, = : no significant difference"""
    try:
        p = ranksums(hv[a], hv[b]).pvalue
    except ValueError:
        p = 1.0
    return "=" if p >= 0.05 else ("+" if np.mean(hv[a]) > np.mean(hv[b]) else "-")


PAIRS = [("DE-TS", "DE"), ("DE", "DSDE"), ("DE-TS", "DSDE")]


def analyse(out):
    run_rows, inst_rows = [], []
    for name in INSTANCES:
        allF = np.vstack([out[(name, a, s)][0] for a in ALGORITHMS for s in range(RUNS) if len(out[(name, a, s)][0])])
        lo, hi = allF.min(axis=0), allF.max(axis=0)
        hv = {a: [hypervolume((out[(name, a, s)][0] - lo) / np.where(hi > lo, hi - lo, 1)) for s in range(RUNS)]
              for a in ALGORITHMS}
        for a in ALGORITHMS:
            for s in range(RUNS):
                F, sec = out[(name, a, s)]
                run_rows.append([name, a, s, hv[a][s], len(F), sec])
        best = {a: nd(np.vstack([out[(name, a, s)][0] for s in range(RUNS)])) for a in ALGORITHMS}
        inst_rows.append([name, int(name.split(",")[-1])] +
                         [np.mean(hv[a]) for a in ALGORITHMS] +
                         [verdict(hv, a, b) for a, b in PAIRS] +
                         [np.mean([out[(name, a, s)][1] for s in range(RUNS)]) for a in ALGORITHMS])

        if name.startswith("Ca1-3,5") or name == "Ca1-2,3,15":   # one example plot per size
            plt.figure(figsize=(6, 4))
            for a in ALGORITHMS:
                if not len(best[a]):
                    continue
                B = best[a][np.argsort(best[a][:, 0])]
                plt.step(B[:, 0], B[:, 1], where="post", color=COLORS[a], alpha=0.5)
                plt.scatter(B[:, 0], B[:, 1], color=COLORS[a], label=a)
            plt.xlabel("f1 - dispatch cost ($)")
            plt.ylabel("f2 - operational cost ($)")
            plt.title(f"{name}: combined front of {RUNS} runs")
            plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
            plt.savefig(f"results/pareto_{name}.png", dpi=130); plt.close()

    def write(path, header, rows):
        with open(path, "w") as f:
            f.write(",".join(header) + "\n")
            for r in rows:
                f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + "\n")

    write("results/runs.csv", ["instance", "algorithm", "run", "HV", "front_size", "time_s"], run_rows)
    write("results/instances.csv", ["instance", "n"] + [f"HV_{a}" for a in ALGORITHMS] +
          [f"{a}_vs_{b}" for a, b in PAIRS] + [f"time_{a}" for a in ALGORITHMS], inst_rows)

    summary = []
    for n in sorted({r[1] for r in inst_rows}):
        rs = [r for r in inst_rows if r[1] == n]
        counts = []
        for k in range(len(PAIRS)):
            col = [r[5 + k] for r in rs]
            counts.append(f"{col.count('+')}/{col.count('-')}/{col.count('=')}")
        summary.append([n, len(rs)] + [np.mean([r[2 + i] for r in rs]) for i in range(3)] + counts +
                       [np.mean([r[8 + i] for r in rs]) for i in range(3)])
    write("results/summary.csv", ["n", "instances"] + [f"HV_{a}" for a in ALGORITHMS] +
          [f"{a}_vs_{b}(+/-/=)" for a, b in PAIRS] + [f"time_{a}" for a in ALGORITHMS], summary)

    print("\nMean HV (higher is better)        +/-/= = significantly better / worse / no difference")
    print(f"{'n':>4} {'inst':>4} {'DE':>6} {'DE-TS':>6} {'DSDE':>6} {'DE-TS vs DE':>12} {'DE vs DSDE':>11} "
          f"{'DE-TS vs DSDE':>14}  time DE / DE-TS / DSDE (s)")
    for r in summary:
        print(f"{r[0]:>4} {r[1]:>4} {r[2]:6.3f} {r[3]:6.3f} {r[4]:6.3f} {r[5]:>12} {r[6]:>11} {r[7]:>14}  "
              f"{r[8]:.1f} / {r[9]:.1f} / {r[10]:.1f}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    if "--analyse" in sys.argv:
        analyse(pickle.load(open(FRONTS, "rb")))
    else:
        analyse(run_all())
