# DSDE – the article's algorithm, ported to Python from the authors' public MATLAB/PlatEMO code
# (https://github.com/Yu970623/DSDE-2EVRPLDTW: DSDE.m, EnvironmentalSelection_M.m, ArchiveUpdate.m,
#  NDSort_Mod.m, OperatorDE.m, Ca*_TW.m, aimFcn6.m, instert_cus.m, msecond.m, time_violate.m).
#
# Structure of one run (population N = 20, 2000 evaluations):
#   * Genotype: 10 numbers in [0, 1]. x1..x6 = weights of 6 customer features (time-window centre and width,
#     distance to nearest satellite, demand, time slack, payload-energy sensitivity), x7..x8 = a small
#     "dither" of the customer order, x9 = local-search strength.
#   * Decoding: customers are taken in score order and inserted where the extra energy is smallest
#     (or a new drone trip is opened); then up to 3 small trips are dissolved; then a short intra-trip
#     relocate local search.
#   * Time windows are relaxed (widened) during the first 80 % of the budget, then strict.
#   * Each evaluation batch applies the article's elite-guided / elite-attracted operator (Eq. 52-53).
#   * Offspring: binary tournament on constraint violation, parents from the 10 objective-space
#     neighbours, DE/rand/1 + polynomial mutation with random CR, F, proM, disM each generation.
#   * Environmental selection: Pareto sorting (decision-space niche radius R, Eq. 49-50), NSGA-III
#     reference-point selection for the last front.
#
# Where the authors' code and the article text differ, this port follows the CODE (the code produced
# the published results). The differences are listed in the README.

import numpy as np

from model import (truck_routes, delivery_loads, drone_trip, evaluate_parts, evaluate, add_to_archive, DRONE_CAP,
                   BATTERY, DRONE_SPEED, POWER_C, DRONE_WEIGHT)

D = 10                       # genotype length (obj.D = 10 in the authors' problem files)
EPS = np.finfo(float).eps


# ================================================================== DECODER (aimFcn6.m + instert_cus.m)
class Decoder:
    def __init__(self, p):
        self.p = p
        total = p.demand.sum()
        self.pen_new_route = max(0, 3 * np.ceil(total / 10)) or 1           # fleet(2,2)
        self.pen_new_sat = 0.5 * max(0, 3 * np.ceil(total / 100))           # 0.5 * fleet(1,2)
        if self.pen_new_sat == 0:
            self.pen_new_sat = 3 * self.pen_new_route

    # ---------------------------------------------------------- eval_subroute (instert_cus.m)
    def eval_trip(self, sat, cus, e, l):
        """Feasibility + energy of one trip during construction (satellite ready time = 0).
        Returns (ok, energy, remaining battery ratio)."""
        p = self.p
        dem, pick, dcc, dcs, svc = p.L_dem, p.L_pick, p.L_dcc, p.L_dcs, p.L_svc
        load = 0.0
        for c in cus:
            if not pick[c]:
                load += dem[c]
        prof, max_load = [load], load
        for c in cus:
            load += dem[c] if pick[c] else -dem[c]
            if load > max_load:
                max_load = load
            prof.append(load if load > 0 else 0.0)
        if max_load > DRONE_CAP + 1e-9:
            return False, np.inf, 0.0
        k = 60.0 / DRONE_SPEED
        c1 = cus[0]
        fly = k * dcs[c1][sat]
        t_arr = (e[c1] - fly if e[c1] - fly > 0 else 0.0) + fly
        if t_arr > l[c1] + 1e-9:
            return False, np.inf, 0.0
        t = (t_arr if t_arr > e[c1] else e[c1]) + svc[c1]
        E = (DRONE_WEIGHT + prof[0]) ** 1.5 * POWER_C * fly / 60
        if E > BATTERY + 1e-9:
            return False, np.inf, 0.0
        for i in range(1, len(cus)):
            a, b = cus[i - 1], cus[i]
            fly = k * dcc[a][b]
            t_arr = t + fly
            if t_arr > l[b] + 1e-9:
                return False, np.inf, 0.0
            wait = e[b] - t_arr if e[b] > t_arr else 0.0
            t = t_arr + wait + svc[b]
            E += (DRONE_WEIGHT + prof[i]) ** 1.5 * POWER_C * (fly + wait) / 60
            if E > BATTERY + 1e-9:
                return False, np.inf, 0.0
        last = cus[-1]
        E += (DRONE_WEIGHT + prof[-1]) ** 1.5 * POWER_C * (k * dcs[last][p.L_ret[last]]) / 60
        if E > BATTERY + 1e-9:
            return False, np.inf, 0.0
        return True, E, max(0.0, 1 - E / BATTERY)

    def insert_into(self, trip, c, e, l):
        """Best insertion position of customer c into an existing trip. -> (new trip or None, cost)"""
        sat, cus = trip
        ok0, E0, _ = self.eval_trip(sat, cus, e, l)
        if not ok0:
            E0 = 0.0
        best, best_inc = None, np.inf
        for pos in range(len(cus) + 1):
            cand = cus[:pos] + [c] + cus[pos:]
            ok, En, rem = self.eval_trip(sat, cand, e, l)
            if not ok:
                continue
            inc = En - E0 - 1e-6 * rem
            if inc < best_inc:
                best, best_inc = [sat, cand], inc
        return best, best_inc

    def open_new(self, c, used_sats, e, l):
        """Score of opening a new drone trip for customer c (open_new_subroute in instert_cus.m)."""
        p = self.p
        beta_cov = 0.12 if not used_sats else 0.05
        best_score, best_s = np.inf, 0
        for phase, cands in enumerate((sorted(used_sats), range(p.S))):
            for s in cands:
                ok, Es, rem = self.eval_trip(s, [c], e, l)
                if not ok or Es > BATTERY + 1e-9:
                    continue
                is_new = (not used_sats) or (s not in used_sats)
                score = Es + self.pen_new_route + self.pen_new_sat * is_new - beta_cov * 1 - 1e-6 * rem
                if score < best_score:
                    best_score, best_s = score, s
            if phase == 0 and np.isfinite(best_score):
                break
        return [best_s, [c]], best_score

    # ---------------------------------------------------------- aimFcn6.m
    def priority(self, x, e, l):
        p = self.p
        n = p.n
        e, l = np.asarray(e), np.asarray(l)
        norm1 = lambda v: (v - v.min()) / (v.max() - v.min() + EPS)
        min_dis = p.d_cs.min(axis=1)
        travel = 60 * min_dis / DRONE_SPEED
        feats = [norm1((e + l) / 2), (l - e) / (l - e).max(), norm1(min_dis),
                 p.demand / p.demand.max(), norm1(l - (e + travel)), norm1((5 + p.demand) ** 1.5 * min_dis)]
        w = np.exp(x[:6]) / np.exp(x[:6]).sum()
        score = sum(wk * fk for wk, fk in zip(w, feats))
        idx = np.arange(1, n + 1)
        return score + 0.1 * np.sin(2 * np.pi * (idx / n * x[6] + x[7]))

    def decode(self, x, e, l, sat_ready_fn):
        p = self.p
        score = self.priority(x, e, l)
        hold = list(range(p.n))
        trips, used = [], set()
        while hold:
            order = sorted(hold, key=lambda c: score[c])                     # stable, ascending
            inserted = False
            for c in order[:min(20, len(order))]:
                best_mode, best_cost, best_k, best_trip = 0, np.inf, -1, None
                for k, tr in enumerate(trips):
                    cand, inc = self.insert_into(tr, c, e, l)
                    if cand is not None and inc < best_cost:
                        best_mode, best_cost, best_k, best_trip = 1, inc, k, cand
                new_trip, new_cost = self.open_new(c, used, e, l)
                if new_cost < best_cost:
                    best_mode, best_trip = 2, new_trip
                if best_mode == 1:
                    trips[best_k] = best_trip
                elif best_mode == 2:
                    trips.append(best_trip)
                    used.add(best_trip[0])
                if best_mode:
                    hold.remove(c)
                    inserted = True
                    break
            if not inserted:                                                # force a new trip
                c = hold[0]
                new_trip, _ = self.open_new(c, used, e, l)
                trips.append(new_trip)
                used.add(new_trip[0])
                hold.remove(c)

        # dissolve up to 3 short trips (customers re-inserted into other trips)
        removed = 0
        while len(trips) >= 2 and removed < 3:
            lens = [len(t[1]) for t in trips]
            done = False
            for rr in sorted(range(len(trips)), key=lambda k: lens[k]):
                backup = [[s, list(c)] for s, c in trips]
                cus_r = trips[rr][1]
                del trips[rr]
                ok_all = True
                for c in cus_r:
                    best_cost, best_k, best_trip = np.inf, -1, None
                    for k, tr in enumerate(trips):
                        cand, inc = self.insert_into(tr, c, e, l)
                        if cand is not None and inc < best_cost:
                            best_cost, best_k, best_trip = inc, k, cand
                    if best_k < 0:
                        ok_all = False
                        break
                    trips[best_k] = best_trip
                if ok_all:
                    removed += 1
                    done = True
                    break
                trips = backup
            if not done:
                break

        # intra-trip 1-0 relocate local search (x9 sets the number of rounds)
        rounds = 3 if x[8] < 1 / 3 else (5 if x[8] < 2 / 3 else 10)
        ready = sat_ready_fn(trips)

        def trip_val(s, cus):
            en, late, _, _ = drone_trip(p, s, cus, ready[s], e, l)
            return max(0.0, en - BATTERY) + late, en

        vals = [trip_val(s, c) for s, c in trips]
        for _ in range(rounds):
            improved = False
            for k, (s, cus) in enumerate(trips):
                for i in range(len(cus)):
                    node = cus[i]
                    rest = cus[:i] + cus[i + 1:]
                    for j in range(len(cus)):
                        if j == i:
                            continue
                        pos = j if j < i else j - 1
                        cand = rest[:pos] + [node] + rest[pos:]
                        cv_c, en_c = trip_val(s, cand)
                        cv_b, en_b = vals[k]
                        if cv_c < cv_b - 1e-9 or (abs(cv_c - cv_b) <= 1e-9 and 0.001 * en_c < 0.001 * en_b - 1e-9):
                            trips[k] = [s, cand]
                            vals[k] = (cv_c, en_c)
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break
        return trips


# ================================================================== PlatEMO utilities
def nd_sort(F, n_sort, cons=None):
    """PlatEMO NDSort (ENS-SS), with the constraint handling of PlatEMO when cons is given."""
    F = np.array(F, float)
    if cons is not None:
        inf_rows = np.any(cons > 0, axis=1)
        if inf_rows.any():
            F[inf_rows] = F.max(axis=0) + np.maximum(0, cons[inf_rows]).sum(axis=1, keepdims=True)
    U, loc = np.unique(F, axis=0, return_inverse=True)
    loc = loc.ravel()
    table = np.bincount(loc, minlength=len(U))
    order = np.lexsort(U.T[::-1])
    U = U[order]
    table = table[order]
    N, M = U.shape
    front = np.full(N, np.inf)
    max_f = 0
    while table[front < np.inf].sum() < min(n_sort, len(loc)):
        max_f += 1
        for i in range(N):
            if front[i] == np.inf:
                dominated = False
                for j in range(i - 1, -1, -1):
                    if front[j] == max_f:
                        m = 1
                        while m < M and U[i, m] >= U[j, m]:
                            m += 1
                        dominated = m >= M
                        if dominated or M == 2:
                            break
                if not dominated:
                    front[i] = max_f
    out = np.empty(N)
    out[order] = front
    return out[loc], max_f


def nd_sort_mod(F, cons, n_sort, X, R):
    """NDSort_Mod.m: dominance counts only between solutions closer than R in decision space."""
    F = np.array(F, float)
    inf_rows = np.any(cons > 0, axis=1)
    if inf_rows.any():
        F[inf_rows] = F.max(axis=0) + np.maximum(0, cons[inf_rows]).sum(axis=1, keepdims=True)
    order = np.lexsort(F.T[::-1])
    F, X = F[order], X[order]
    dist = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    N, M = F.shape
    front = np.full(N, np.inf)
    max_f = 0
    while (front < np.inf).sum() < n_sort:
        max_f += 1
        for i in range(N):
            if front[i] == np.inf:
                dominated = False
                for j in range(i - 1, -1, -1):
                    if front[j] == max_f:
                        if dist[i, j] > R or np.all(F[i] == F[j]):
                            continue
                        m = 1
                        while m < M and F[i, m] >= F[j, m]:
                            m += 1
                        dominated = m >= M
                        if dominated or M == 2:
                            break
                if not dominated:
                    front[i] = max_f
    out = np.empty(N)
    out[order] = front
    return out, max_f


def uniform_points(N, M=2):
    H = 1
    while H + M <= N:          # nchoosek(H+M, M-1) for M = 2
        H += 1
    W = np.array([[i, H - i] for i in range(H + 1)], float) / H
    return np.maximum(W, 1e-6)


def last_selection(F1, F2, K, Z, zmin, rng):
    """NSGA-III niching on reference points Z (LastSelection in EnvironmentalSelection_M.m)."""
    P = np.vstack([F1, F2]) - zmin
    N, M = P.shape
    N1 = len(F1)
    w = np.zeros((M, M)) + 1e-6 + np.eye(M)
    extreme = [int(np.argmin(np.max(P / w[i], axis=1))) for i in range(M)]
    try:
        a = 1 / np.linalg.solve(P[extreme], np.ones(M))
        if np.any(~np.isfinite(a)) or np.any(a <= 1e-12):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        a = P.max(axis=0)
        a[a <= 0] = 1.0
    P = P / a
    norms = np.linalg.norm(P, axis=1)
    cosine = (P @ Z.T) / np.maximum(norms[:, None] * np.linalg.norm(Z, axis=1)[None, :], 1e-300)
    cosine[norms == 0] = 1.0
    dist = norms[:, None] * np.sqrt(np.maximum(0, 1 - cosine ** 2))
    pi, d = dist.argmin(axis=1), dist.min(axis=1)
    rho = np.bincount(pi[:N1], minlength=len(Z)).astype(float)
    choose = np.zeros(N - N1, bool)
    zchoose = np.ones(len(Z), bool)
    while choose.sum() < K:
        temp = np.where(zchoose)[0]
        jmin = temp[rho[temp] == rho[temp].min()]
        j = jmin[rng.integers(len(jmin))]
        I = np.where(~choose & (pi[N1:] == j))[0]
        if len(I):
            s = I[np.argmin(d[N1 + I])] if rho[j] == 0 else I[rng.integers(len(I))]
            choose[s] = True
            rho[j] += 1
        else:
            zchoose[j] = False
    return choose


def tournament(cv, N, rng):
    _, rank = np.unique(cv, return_inverse=True)
    parents = rng.integers(len(cv), size=(2, N))
    best = np.argmin(rank[parents], axis=0)
    return parents[best, np.arange(N)]


def operator_de(P1, P2, P3, CR, F, proM, disM, rng):
    N, Dm = P1.shape
    site = rng.random((N, Dm)) < CR
    off = P1.copy()
    off[site] += F * (P2[site] - P3[site])
    off = np.clip(off, 0, 1)
    site = rng.random((N, Dm)) < proM / Dm
    mu = rng.random((N, Dm))
    t = site & (mu <= 0.5)
    off[t] += ((2 * mu[t] + (1 - 2 * mu[t]) * (1 - off[t]) ** (disM + 1)) ** (1 / (disM + 1)) - 1)
    t = site & (mu > 0.5)
    off[t] += (1 - (2 * (1 - mu[t]) + 2 * (mu[t] - 0.5) * (1 - (1 - off[t])) ** (disM + 1)) ** (1 / (disM + 1)))
    return off


def neighbor_sort(F, zmin, rng):
    V = F - zmin
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-300)
    cos = V @ V.T - 3 * np.eye(len(F))
    order = np.argsort(-cos, axis=1, kind="stable")[:, :10]
    pick = np.array([rng.choice(10, 2, replace=False) for _ in range(len(F))])
    return order[np.arange(len(F)), pick[:, 0]], order[np.arange(len(F)), pick[:, 1]]


def archive_update(X, F, C, S, N, rng):
    """ArchiveUpdate.m: feasible non-dominated solutions, at most N, niche-based deletion."""
    feas = np.all(C <= 0, axis=1)
    X, F, C, S = X[feas], F[feas], C[feas], [s for s, k in zip(S, feas) if k]
    if len(F) == 0:
        return X, F, C, S
    fr, _ = nd_sort(F, 1)
    keep = np.where(fr == 1)[0]
    keep = keep[rng.permutation(len(keep))]
    X, F, C, S = X[keep], F[keep], C[keep], [S[k] for k in keep]
    if len(F) > N:
        Fn = (F - F.min(axis=0)) / np.maximum(F.max(axis=0) - F.min(axis=0), 1e-300)
        d = np.linalg.norm(Fn[:, None] - Fn[None, :], axis=2)
        np.fill_diagonal(d, np.inf)
        r = np.sort(d, axis=1)[:, min(2, d.shape[1] - 1)].mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            Rm = np.fmin(d / r, 1)          # MATLAB min() ignores NaN
        alive = list(range(len(F)))
        while len(alive) > N:
            sub = Rm[np.ix_(alive, alive)]
            worst = int(np.argmax(1 - np.prod(sub, axis=1)))
            del alive[worst]
        X, F, C, S = X[alive], F[alive], C[alive], [S[k] for k in alive]
    return X, F, C, S


# ================================================================== DSDE main loop (DSDE.m)
class DSDE:
    def __init__(self, p, budget=2000, N=20, seed=0, update_time=True):
        self.p, self.maxFE, self.N = p, budget, N
        self.update_time = update_time      # DSDE.m lines 67-68: commented out in the published code, enabled here
        self.rng = np.random.default_rng(seed)
        self.dec = Decoder(p)
        self.FE = 0
        self.elite = 0.5 * np.ones(D)

    def windows(self):
        ratio = 1 + np.exp(-15 * (self.FE / (0.8 * self.maxFE) - 0.5))
        y = 0.5 - 0.5 / ratio
        if self.FE > 0.8 * self.maxFE:
            y = 0.0
        return self.p.e * (1 - y), self.p.l * (1 + y), ratio

    def evaluation(self, X):
        """Ca*_TW.m Evaluation for DSDE: elite operators, normalisation, decoding, objectives."""
        p, rng = self.p, self.rng
        e, l, ratio = self.windows()
        beta, eta = 1 - (0.5 - 0.5 / ratio), 1 - 1 / ratio
        X = X.copy()
        n = len(X)
        n1 = int(np.floor(n * eta + 0.5))
        idx = rng.permutation(n)
        m1, m2 = idx[:n1], idx[n1:]
        if len(m1):
            X[m1] += eta * (rng.random((len(m1), D)) - 0.5) * (self.elite - 0.5)
        if len(m2):
            diff = self.elite - X[m2]
            X[m2] += beta * np.abs(diff) * diff
        lo, hi = X.min(axis=1, keepdims=True), X.max(axis=1, keepdims=True)
        rngs = hi - lo
        rngs[rngs == 0] = 1
        X = np.nan_to_num((X - lo) / rngs)

        sat_ready = lambda trips: truck_routes(p, delivery_loads(p, trips))[2]
        e, l = e.tolist(), l.tolist()
        F, C, S = np.zeros((n, 2)), np.zeros((n, 5)), []
        for i in range(n):
            sol = self.dec.decode(X[i], e, l, sat_ready)
            f1, f2, bat_ex, load_ex, late = evaluate_parts(p, sol, e, l)
            F[i] = f1, f2
            # authors' code: c1 (payload) is never filled in msecond.m -> 0; c5 = c1 + c2 + c3 + c4
            C[i] = [0.0, bat_ex, 0.0, late, bat_ex + late]
            S.append(sol)
        self.elite = X[int(np.argmin(F.sum(axis=1)))].copy()
        self.FE += n
        return X, F, C, S

    def update_time_cv(self, S, C):
        """DSDE.m Update_time (lines 108-118): the windows change every generation, so the lateness of the stored
        routes is recomputed with the current windows; if it is above epsilon (always 0 in the code) con(4) and
        con(5) are replaced. Objectives are not touched and no evaluation is counted (the code calls
        time_violate directly). The published code defines this function but its calls are commented out."""
        e, l, _ = self.windows()
        e, l = e.tolist(), l.tolist()
        C = C.copy()
        for i, sol in enumerate(S):
            new = evaluate_parts(self.p, sol, e, l)[4]
            if new > 0:
                C[i, 4] = C[i, 4] - C[i, 3] + new
                C[i, 3] = new
        return C

    def env_selection(self, X, F, C, S, R, W, zmin):
        N, rng = self.N, self.rng
        if self.FE > 0.8 * self.maxFE:
            front, max_f = nd_sort(F, N, C)
        elif R > D ** (1 / 3) / 2:
            front, max_f = nd_sort(F, N)
        else:
            front, max_f = nd_sort_mod(F, C, N, X, R)
        first = np.where(front <= 1)[0]                     # Move(): far-away first-front points -> front 2
        sums = F[first].sum(axis=1)
        front[first[sums / sums.min() > 4]] = 2
        for f in range(1, int(max_f) + 2):
            if (front <= f).sum() >= N:
                max_f = f
                break
        nxt = front < max_f
        last = np.where(front == max_f)[0]
        choose = last_selection(F[nxt], F[last], N - nxt.sum(), W, zmin, rng)
        nxt[last[choose]] = True
        k = np.where(nxt)[0]
        return X[k], F[k], C[k], [S[i] for i in k]

    def run(self, hook=None):
        """Returns the non-dominated members of the final population (what the authors' code outputs) that are
        feasible under the ORIGINAL constraints: [(f, solution), ...]. `hook` is for analysis."""
        p, N, rng = self.p, self.N, self.rng
        X, F, C, S = self.evaluation(rng.random((N, D)))
        AX, AF, AC, AS = archive_update(X, F, C, S, N, rng)
        maxgen = self.maxFE / N
        mu, sigma, is_cov = maxgen / 2, 0.0, False
        P_pre, ROC_P = 1.0, 1.0
        W = uniform_points(N)
        zmin = F.min(axis=0)
        gen = 0
        while self.FE + N <= self.maxFE:
            gen += 1
            cv = np.maximum(0, C).sum(axis=1)
            pool = tournament(cv, N, rng)
            m1, m2 = neighbor_sort(F[pool], zmin, rng)
            CR, Fde, proM, disM = rng.random(4)
            Xo = operator_de(X[pool], X[pool][m1], X[pool][m2], CR, Fde, proM, disM, rng)
            Xo, Fo, Co, So = self.evaluation(Xo)
            zmin = np.minimum(zmin, Fo.min(axis=0))
            with np.errstate(divide="ignore", invalid="ignore"):
                R = D ** (1 / 3) * (1 - np.exp(-((self.FE / N - mu) ** 2) / np.float64(2 * sigma ** 2)))
            if self.update_time:                       # DSDE.m lines 67-68
                C = self.update_time_cv(S, C)
                AC = self.update_time_cv(AS, AC.reshape(-1, 5))
            X, F, C, S = self.env_selection(np.vstack([X, Xo]), np.vstack([F, Fo]), np.vstack([C, Co]),
                                            S + So, R, W, zmin)
            AX, AF, AC, AS = archive_update(np.vstack([AX.reshape(-1, D), X, Xo]),
                                            np.vstack([AF.reshape(-1, 2), F, Fo]),
                                            np.vstack([AC.reshape(-1, 5), C, Co]), AS + S + So, N, rng)
            mean_P = F.sum() / N
            if (self.FE / N) % 2 == 0:
                ROC_P, P_pre = abs((mean_P - P_pre) / P_pre), mean_P
            fr, _ = nd_sort(F, np.inf)
            PND = (fr == 1).sum() / len(F)
            if PND > 0.9 and ROC_P < 1e-3 and not is_cov:
                sigma = np.floor(abs(mu - self.FE / N) / 3)
                is_cov = True
            if hook is not None:
                hook(self, gen, (F, C, S), (AF, AS))
        return self.final_result(F, S)

    def final_result(self, F, S):
        """The authors' code outputs the final population with its STORED objective values. We keep that and
        only drop the (rare) plans that are still late or over the battery under the original constraints;
        nothing is decoded again and no evaluation is spent."""
        result = []
        for f, sol in zip(F, S):
            real_f, cv = evaluate(self.p, sol)
            if cv <= 1e-9:
                add_to_archive(result, np.array(real_f), sol, 0.0)
        return result


def run(p, budget=2000, seed=0, N=20, update_time=True):
    """Article's DSDE. Returns [(f, solution), ...] (feasible, non-dominated).
    update_time=False gives the published code exactly as it is (its Update_time calls commented out)."""
    return DSDE(p, budget=budget, N=N, seed=seed, update_time=update_time).run()


if __name__ == "__main__":
    import sys
    from model import Problem
    p = Problem(sys.argv[1] if len(sys.argv) > 1 else "data/Ca1-2,3,15.csv")
    for f, s in sorted(run(p), key=lambda a: a[0][0]):
        print(f"f1={f[0]:.2f}  f2={f[1]:.3f}  drones={len(s)}")
