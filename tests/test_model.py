"""Run with:  python -m pytest -q"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import Problem, evaluate, drone_trip, truck_routes, delivery_loads, BATTERY, DRONE_CAP
import hybrid
import dsde

DATA = os.path.join(ROOT, "data")


def test_model_matches_article_reference_solution():
    """A non-dominated solution in the authors' ALNS archive for Ca1-2,3,15 has objectives (25.94, 1.6115);
    the article's Table 6 reports [25.9, 1.6] for this instance."""
    p = Problem(os.path.join(DATA, "Ca1-2,3,15.csv"))
    sol = [[1, [6, 3, 8]], [1, [4, 0, 11, 13, 9, 7]], [1, [2, 1]], [1, [12, 14, 10, 5]]]
    f, cv = evaluate(p, sol)
    assert np.allclose(f, [25.94, 1.6115], atol=1e-3) and cv == 0


def test_dsde_port_reproduces_article_table6_instance():
    """Article Table 6, DSDE on Ca1_23_15: [25.9, 1.6]; [29.3, 1.6]."""
    p = Problem(os.path.join(DATA, "Ca1-2,3,15.csv"))
    F = sorted(tuple(np.round(f, 1)) for f, _ in dsde.run(p, seed=1))
    assert F == [(25.9, 1.6), (29.3, 1.6)]


def test_our_decoder_keeps_hard_constraints_and_visits_every_customer_once():
    p = Problem(os.path.join(DATA, "Ca2-3,5,30.csv"))
    rng = np.random.default_rng(0)
    for _ in range(50):
        sol = hybrid.decode(p, rng.random(hybrid.dimension(p)))
        assert sorted(c for _, r in sol for c in r) == list(range(p.n))
        ready = truck_routes(p, delivery_loads(p, sol))[2]
        for s, r in sol:
            e, late, load, _ = drone_trip(p, s, r, ready[s])
            assert e <= BATTERY + 1e-9 and load <= DRONE_CAP + 1e-9


def test_encode_roundtrip_is_valid():
    p = Problem(os.path.join(DATA, "Ca1-2,3,30.csv"))
    rng = np.random.default_rng(1)
    sol = hybrid.decode(p, rng.random(hybrid.dimension(p)))
    x = hybrid.encode(p, sol, rng)
    assert x.shape == (hybrid.dimension(p),) and np.all((x >= 0) & (x <= 1))
    assert sorted(c for _, r in hybrid.decode(p, x) for c in r) == list(range(p.n))


def test_dsde_published_code_reports_late_plans_without_update_time():
    """Finding: with the Update_time calls commented out (as published) the reported plans are late."""
    p = Problem(os.path.join(DATA, "Ca1-2,3,15.csv"))
    alg = dsde.DSDE(p, seed=0, update_time=False)
    cap = {}
    alg.run(hook=lambda self, gen, pop, arch: cap.update(pop=pop))
    F, C, S = cap["pop"]
    reported = [sol for c, sol in zip(C, S) if np.all(c <= 0)]
    assert reported and all(evaluate(p, sol)[1] > 0 for sol in reported)


def test_all_algorithms_return_feasible_nondominated_sets():
    p = Problem(os.path.join(DATA, "Ca1-2,3,15.csv"))
    runs = [lambda: hybrid.run(p, budget=600, hybrid=False, seed=1),
            lambda: hybrid.run(p, budget=600, hybrid=True, seed=1),
            lambda: dsde.run(p, budget=600, seed=1)]
    for run in runs:
        res = run()
        assert res
        F = np.array([f for f, _ in res])
        for f, sol in res:
            g, cv = evaluate(p, sol)
            assert cv == 0 and np.allclose(f, g)
        for i in range(len(F)):
            assert not any(np.all(F[j] <= F[i]) and np.any(F[j] < F[i]) for j in range(len(F)))


def test_tabu_search_improves_or_keeps_the_archive():
    """Tabu Search started from a decoded solution must keep it or find solutions that dominate/extend it."""
    p = Problem(os.path.join(DATA, "Ca1-3,5,30.csv"))
    start = hybrid.decode(p, np.random.default_rng(3).random(hybrid.dimension(p)))
    f0, cv0 = evaluate(p, start)
    archive = []
    if cv0 == 0:
        archive.append((f0, start))
    counter = [300]
    hybrid.tabu_search(p, start, archive, counter, np.random.default_rng(0))
    assert counter[0] < 300 - 16                      # more than one iteration was carried out
    for f, sol in archive:
        g, cv = evaluate(p, sol)
        assert cv == 0 and np.allclose(f, g)


def test_simulation_matches_model():
    """The animation's timing gives the same drone energy as the model, and every customer is served in time."""
    import simulation
    from model import drone_trip, truck_routes, delivery_loads
    p = Problem("data/Ca2-3,5,30.csv")
    for f, sol in hybrid.run(p, budget=400, hybrid=True, seed=0):
        tl = simulation.timeline(p, sol)
        ready = truck_routes(p, delivery_loads(p, sol))[2]
        for (sat, route), d in zip(sol, tl["drones"]):
            assert abs(drone_trip(p, sat, route, ready[sat])[0] - d["energy"]) < 1e-6
        assert sorted(tl["served"]) == list(range(p.n))
        assert all(arrive <= p.l[c] + 1e-6 for c, (arrive, _) in tl["served"].items())


def test_tabu_share_is_respected():
    """The Tabu Search never uses more than its share of the budget (30 % for 15 customers)."""
    p = Problem("data/Ca1-2,3,15.csv")
    used = [0]
    original = hybrid.tabu_search

    def counting(p, start, archive, counter, rng, **kw):
        before = counter[0]
        result = original(p, start, archive, counter, rng, **kw)
        used[0] += before - counter[0]
        return result

    hybrid.tabu_search = counting
    try:
        hybrid.run(p, budget=2000, hybrid=True, seed=0)
    finally:
        hybrid.tabu_search = original
    assert hybrid.tabu_share(15) == 0.3 and 0 < used[0] <= 0.3 * 2000
