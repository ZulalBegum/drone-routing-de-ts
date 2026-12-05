# Problem model of the article (shared by dsde.py and de_ts.py)
#
# Yu et al. (2027), "Multi-objective two-echelon vehicle-drone routing with load-dependent drone under
# pickup delivery time windows", Transportation Research Part E 217, 105195.
# Parameter values follow the article and the authors' public code
# (https://github.com/Yu970623/DSDE-2EVRPLDTW).
#
# 1st echelon: trucks carry delivery parcels from a depot to satellites.
# 2nd echelon: drones leave a satellite, serve customers (delivery or pickup) inside their time windows
#              and return to the satellite nearest to their last customer.
#
# f1 = dispatch cost    = 12.5 * trucks + 3.36 * drone trips
# f2 = operational cost = 0.1286 * truck km + 0.001 * drone energy (Wh)
# Constraints: drone payload <= 10 kg, drone energy <= 550 Wh, time windows (lateness must be 0)
#
# A solution is a list of drone trips: [[launch satellite, [customer, customer, ...]], ...]

import csv
from itertools import permutations

import numpy as np

TRUCK_COST, DRONE_COST = 12.5, 3.36
TRUCK_KM_COST, ENERGY_COST = 0.1286, 0.001
TRUCK_CAP, DRONE_CAP = 100.0, 10.0       # kg
DRONE_WEIGHT, BATTERY = 5.0, 550.0       # kg, Wh
TRUCK_SPEED, DRONE_SPEED = 30.0, 10.0    # km/h
POWER_C = 9.81 ** 3 / np.sqrt(2 * 1.225 * np.pi * 10 ** 2 * 4)   # power constant (as in the authors' code)


class Problem:
    def __init__(self, path):
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        dep = [r for r in rows if r["type"] == "depot"]
        sat = [r for r in rows if r["type"] == "sat"]
        cus = [r for r in rows if r["type"] == "cust"]
        xy = lambda rs: np.array([[float(r["latitude"]), float(r["longitude"])] for r in rs]) / 10  # km
        self.name = path.replace("\\", "/").split("/")[-1].replace(".csv", "")
        self.depots, self.sats, self.customers = xy(dep), xy(sat), xy(cus)
        self.demand = np.array([float(r["demand"]) for r in cus]) / 10                      # kg
        self.pickup = np.array([r["customer type"] == "pickup" for r in cus])
        self.e = np.array([float(r["start TW"]) for r in cus])                              # minutes
        self.l = np.array([float(r["end TW"]) for r in cus])
        self.service_sat = np.array([float(r["service time"]) for r in sat])
        self.service = np.array([float(r["service time"]) for r in cus])
        self.n, self.S, self.P = len(cus), len(sat), len(dep)

        dist = lambda A, B: np.linalg.norm(A[:, None] - B[None, :], axis=2)
        self.d_cc = dist(self.customers, self.customers)
        self.d_cs = dist(self.customers, self.sats)
        self.d_ds = dist(self.depots, self.sats)
        self.d_ss = dist(self.sats, self.sats)
        self.sat_order = np.argsort(self.d_cs, axis=1)          # satellites from nearest to farthest
        self.return_sat = self.sat_order[:, 0]                  # drone returns to nearest satellite
        self.truck_cache = {}
        # plain Python lists: much faster than NumPy for the scalar look-ups in the trip simulations
        self.L_dcc, self.L_dcs = self.d_cc.tolist(), self.d_cs.tolist()
        self.L_dem, self.L_pick = self.demand.tolist(), self.pickup.tolist()
        self.L_svc, self.L_ret = self.service.tolist(), self.return_sat.tolist()


def power(load):
    """Drone power (W) with a given payload (kg)."""
    return (DRONE_WEIGHT + load) ** 1.5 * POWER_C


# ------------------------------------------------------------------ 1st echelon (trucks)
def truck_routes(p, loads):
    """Delivery load per satellite -> (number of trucks, km, satellite ready times, routes).
    Fewest trucks first, then shortest distance (same rule as the authors' code)."""
    used = tuple(s for s in range(p.S) if loads[s] > 1e-9)
    key = (used, round(sum(loads), 6) <= TRUCK_CAP)
    if key in p.truck_cache:
        return p.truck_cache[key]
    groups = ([list(used)] if key[1] else first_fit(used, loads)) if used else []
    trucks, km, routes = 0, 0.0, []
    for g in groups:
        best = None
        for d in range(p.P):
            for order in permutations(g):
                km_r = p.d_ds[d, order[0]] + sum(p.d_ss[a, b] for a, b in zip(order[:-1], order[1:])) \
                    + p.d_ds[d, order[-1]]
                if best is None or km_r < best[0]:
                    best = (km_r, d, order)
        trucks += 1
        km += best[0]
        routes.append((best[1], list(best[2])))
    ready = np.zeros(p.S)                         # time a satellite can launch drones (minutes)
    for d, order in routes:
        t = 60 * p.d_ds[d, order[0]] / TRUCK_SPEED
        for i, s in enumerate(order):
            if i > 0:
                t += p.service_sat[order[i - 1]] + 60 * p.d_ss[order[i - 1], s] / TRUCK_SPEED
            ready[s] = t + p.service_sat[s]
    p.truck_cache[key] = (trucks, km, ready, routes)
    return p.truck_cache[key]


def first_fit(used, loads):
    groups, room = [], []
    for s in sorted(used, key=lambda s: -loads[s]):
        for g in range(len(groups)):
            if loads[s] <= room[g]:
                groups[g].append(s); room[g] -= loads[s]; break
        else:
            groups.append([s]); room.append(TRUCK_CAP - loads[s])
    return groups


def delivery_loads(p, sol):
    loads = np.zeros(p.S)
    for sat, route in sol:
        loads[sat] += sum(p.demand[c] for c in route if not p.pickup[c])
    return loads


# ------------------------------------------------------------------ 2nd echelon (drones)
def drone_trip(p, sat, route, ready, e=None, l=None):
    """Simulates one drone trip. Returns (energy Wh, lateness min, max payload kg, max wait min).
    Take-off is delayed so the drone does not hover before its first customer.
    e, l: time windows to use (default: the instance's own windows)."""
    e = p.e if e is None else e
    l = p.l if l is None else l
    dem, pick, dcc, dcs, svc = p.L_dem, p.L_pick, p.L_dcc, p.L_dcs, p.L_svc
    k = 60.0 / DRONE_SPEED
    load = 0.0
    for c in route:
        if not pick[c]:
            load += dem[c]                                          # delivery parcels loaded at start
    max_load, max_wait = load, 0.0
    c = route[0]
    fly = k * dcs[c][sat]
    t = (ready if ready > e[c] - fly else e[c] - fly) + fly
    energy = (DRONE_WEIGHT + load) ** 1.5 * POWER_C * fly / 60
    late = t - l[c] if t > l[c] else 0.0
    t = (t if t > e[c] else e[c]) + svc[c]
    load += dem[c] if pick[c] else -dem[c]
    if load > max_load:
        max_load = load
    for i in range(1, len(route)):
        a, b = route[i - 1], route[i]
        fly = k * dcc[a][b]
        t += fly
        wait = e[b] - t if e[b] > t else 0.0                        # hover until time window opens
        energy += (DRONE_WEIGHT + load) ** 1.5 * POWER_C * (fly + wait) / 60
        if t > l[b]:
            late += t - l[b]
        if wait > max_wait:
            max_wait = wait
        t = (t if t > e[b] else e[b]) + svc[b]
        load += dem[b] if pick[b] else -dem[b]
        if load > max_load:
            max_load = load
    last = route[-1]
    energy += (DRONE_WEIGHT + load) ** 1.5 * POWER_C * (k * dcs[last][p.L_ret[last]]) / 60
    return energy, late, max_load, max_wait


def evaluate_parts(p, sol, e=None, l=None):
    """-> (f1, f2, battery excess Wh, payload excess kg, total lateness min)"""
    trucks, km, ready, _ = truck_routes(p, delivery_loads(p, sol))
    energy = late = bat_ex = load_ex = 0.0
    for sat, route in sol:
        en, lt, ld, _ = drone_trip(p, sat, route, ready[sat], e, l)
        energy += en
        late += lt
        bat_ex += max(0.0, en - BATTERY)
        load_ex += max(0.0, ld - DRONE_CAP)
    f1 = TRUCK_COST * trucks + DRONE_COST * len(sol)
    f2 = TRUCK_KM_COST * km + ENERGY_COST * energy
    return f1, f2, bat_ex, load_ex, late


def evaluate(p, sol):
    """(objectives [f1, f2], CV) with the instance's real time windows. Feasible <=> CV == 0."""
    f1, f2, bat_ex, load_ex, late = evaluate_parts(p, sol)
    return np.array([f1, f2]), bat_ex + load_ex + late


def details(p, sol):
    """Everything the user interface needs to draw and list a solution."""
    trucks, km, ready, troutes = truck_routes(p, delivery_loads(p, sol))
    drones = []
    for sat, route in sol:
        e, late, load, _ = drone_trip(p, sat, route, ready[sat])
        drones.append(dict(sat=sat, route=route, end_sat=int(p.return_sat[route[-1]]),
                           energy=e, lateness=late, max_load=load))
    return dict(truck_routes=troutes, truck_km=km, drones=drones)


# ------------------------------------------------------------------ Pareto helpers
def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def add_to_archive(archive, f, sol, cv):
    """Archive of FEASIBLE non-dominated solutions: [(f, sol), ...]"""
    if cv > 1e-9:
        return False
    for g, _ in archive:
        if np.all(g <= f):
            return False
    archive[:] = [(g, s) for g, s in archive if not dominates(f, g)] + [(f, sol)]
    return True


def hypervolume(F, ref=(1.1, 1.1)):
    """Hypervolume of a normalized 2-objective front (higher = better)"""
    F = sorted(tuple(f) for f in F if f[0] < ref[0] and f[1] < ref[1])
    hv, prev_y = 0.0, ref[1]
    for x, y in F:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)
            prev_y = y
    return hv
