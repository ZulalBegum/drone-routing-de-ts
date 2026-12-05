# DE-TS – our hybrid: the article's DSDE (dsde.py, unchanged) + a memory-based Pareto Tabu Search
#
# Every `ls_every` generations, Tabu Search starts from the two extreme solutions found so far (lowest f1 and
# lowest f2) and makes small changes to the routes. Every non-dominated feasible neighbour it meets is kept
# in a Tabu archive. The final answer is the non-dominated set of DSDE's result and the Tabu archive.
#
# Fair comparison: Tabu Search evaluations are taken from the SAME budget of 2000 evaluations, and at most
# `ls_ratio` (50 %) of the budget may go to Tabu Search.
#
# Why no "write back" into the DE population? In the authors' DSDE a genotype is 10 strategy weights, not a
# route, so a route improved by Tabu Search cannot be turned back into a genotype.

import numpy as np

from model import Problem, evaluate, truck_routes, delivery_loads, drone_trip, add_to_archive, BATTERY, DRONE_CAP
from dsde import DSDE

K_SAT = 2   # a customer that gets its own drone is launched from one of its 2 nearest satellites


# ------------------------------------------------------------------ neighbourhood
def trip_ok(p, sat, route, ready):
    en, late, load, _ = drone_trip(p, sat, route, ready)
    return en <= BATTERY + 1e-9 and load <= DRONE_CAP + 1e-9


def neighbor(p, sol, rng):
    """Random small change. Returns (new solution, tabu attribute) or None if payload/battery fail."""
    new = [[s, list(r)] for s, r in sol]
    k = len(new)
    move = rng.choice(["swap_order", "relocate", "exchange", "merge", "new_trip", "move_trip"])
    if k < 2 and move in ("relocate", "exchange", "merge"):
        move = "new_trip"
    if move == "swap_order":                       # swap two customers inside one trip
        a = rng.integers(k)
        r = new[a][1]
        if len(r) < 2:
            return None
        i, j = rng.choice(len(r), 2, replace=False)
        attr = frozenset((r[i], r[j]))
        r[i], r[j] = r[j], r[i]
    elif move == "relocate":                       # move a customer to another trip (time-window order)
        a, b = rng.choice(k, 2, replace=False)
        c = new[a][1].pop(rng.integers(len(new[a][1])))
        rb = new[b][1]
        rb.insert(int(np.searchsorted([p.e[x] for x in rb], p.e[c])), c)
        attr = frozenset((c,))
    elif move == "exchange":                       # exchange two customers between trips
        a, b = rng.choice(k, 2, replace=False)
        i, j = rng.integers(len(new[a][1])), rng.integers(len(new[b][1]))
        ci, cj = new[a][1][i], new[b][1][j]
        new[a][1][i], new[b][1][j] = cj, ci
        attr = frozenset((ci, cj))
    elif move == "merge":                          # one drone serves the customers of two trips
        a, b = rng.choice(k, 2, replace=False)
        new[a][1] = sorted(new[a][1] + new[b][1], key=lambda c: p.e[c])
        new[b][1] = []
        attr = None
    elif move == "new_trip":                       # give a customer its own drone
        a = rng.integers(k)
        c = new[a][1].pop(rng.integers(len(new[a][1])))
        new.append([int(p.sat_order[c][rng.integers(K_SAT)]), [c]])
        attr = frozenset((c,))
    else:                                          # launch a whole trip from another satellite
        a = rng.integers(k)
        others = [s for s in range(p.S) if s != new[a][0]]
        new[a][0] = int(others[rng.integers(len(others))])
        attr = ("trip", frozenset(new[a][1]))
    new = [[s, r] for s, r in new if r]
    ready = truck_routes(p, delivery_loads(p, new))[2]
    before = {(s, tuple(r)) for s, r in sol}
    for s, r in new:                               # payload + battery are hard for the trips THIS move changed;
        if (s, tuple(r)) not in before and not trip_ok(p, s, r, ready[s]):   # a violation already in the start
            return None                            # solution only counts as CV (Tabu Search may repair it)
    return new, attr


def cdp(fa, ca, fb, cb):
    """Constrained dominance: smaller violation wins; equal violation -> Pareto dominance."""
    if abs(ca - cb) > 1e-9:
        return ca < cb
    return bool(np.all(fa <= fb) and np.any(fa < fb))


def tabu_search(p, start, archive, counter, rng, iterations=10, n_neighbors=15):
    """Pareto Tabu Search. counter = [evaluations left]. Feasible non-dominated neighbours go to `archive`."""
    tenure = max(3, min(10, p.n // 4))
    tabu = {}
    cur = start
    f_cur, cv_cur = evaluate(p, cur)
    counter[0] -= 1
    for it in range(iterations):
        cands = []
        for _ in range(n_neighbors):
            if counter[0] <= 0:
                break
            nb = neighbor(p, cur, rng)
            counter[0] -= 1
            if nb is None:
                continue
            f, cv = evaluate(p, nb[0])
            cands.append((f, cv, nb[0], nb[1]))
        if not cands:
            break
        # aspiration: a tabu move is allowed if it would enter the archive
        allowed = [c for c in cands if c[3] is None or tabu.get(c[3], -1) < it or
                   (c[1] <= 1e-9 and not any(np.all(g <= c[0]) for g, _ in archive))]
        if not allowed:
            continue
        # PARETO (constrained) dominance instead of one weighted cost
        nd = [a for a in allowed if not any(cdp(b[0], b[1], a[0], a[1]) for b in allowed)]
        for f, cv, s, _ in nd:
            add_to_archive(archive, f, s, cv)
        better = [a for a in nd if cdp(a[0], a[1], f_cur, cv_cur)]
        options = better or nd
        f_cur, cv_cur, cur, attr = options[rng.integers(len(options))]
        if attr is not None:
            tabu[attr] = it + tenure
    return cur


# ------------------------------------------------------------------ hybrid
def run(p, budget=2000, seed=0, N=20, ls_every=5, ls_count=2, ls_ratio=0.5, ts_iters=10, ts_neighbors=15,
        ts_start=0.0):
    """Our DE-TS hybrid. Returns [(f, solution), ...] (feasible, non-dominated)."""
    alg = DSDE(p, budget=budget, N=N, seed=seed)
    alg.extra = []                       # Tabu archive (feasible with the real time windows)
    rng = np.random.default_rng(seed + 10_000)
    state = {"tabu_used": 0}

    def hook(alg, gen, pop, arch, reserve):
        start_fe = ts_start * alg.maxFE
        if alg.FE <= start_fe or gen % ls_every or state["tabu_used"] > ls_ratio * (alg.FE - start_fe):
            return
        F, C, S = pop
        AF, AS = arch
        # candidate starts: DSDE archive (+ population if the archive is empty) and the Tabu archive
        cands = [(f, s) for f, s in zip(AF, AS)] or [(F[i], S[i]) for i in np.argsort(C[:, 4])[:2]]
        cands += alg.extra
        Fc = np.array([f for f, _ in cands])
        picks = list(dict.fromkeys([int(np.argmin(Fc[:, 0])), int(np.argmin(Fc[:, 1]))]))
        while len(picks) < min(ls_count, len(cands)):
            picks.append(int(rng.integers(len(cands))))
        for k in picks[:ls_count]:
            left = alg.maxFE - reserve - alg.FE - N        # keep enough budget for the next DSDE generation
            if left <= 0:
                return
            counter = [left]
            tabu_search(p, cands[k][1], alg.extra, counter, rng, ts_iters, ts_neighbors)
            used = left - counter[0]
            alg.FE += used
            state["tabu_used"] += used

    return alg.run(hook=hook)


if __name__ == "__main__":
    import sys
    p = Problem(sys.argv[1] if len(sys.argv) > 1 else "data/Ca1-2,3,15.csv")
    for f, s in sorted(run(p), key=lambda a: a[0][0]):
        print(f"f1={f[0]:.2f}  f2={f[1]:.3f}  drones={len(s)}")
