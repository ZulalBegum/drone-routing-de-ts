# User interface   ->   run with:  streamlit run app.py
import glob
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from model import Problem, details, hypervolume
import hybrid
import dsde
import simulation

COLORS = {"DE": "tab:green", "DE-TS": "tab:blue", "DSDE (article)": "tab:red"}

st.set_page_config(page_title="Truck-drone routing", layout="wide")
st.title("Two-Echelon Truck–Drone Routing: our DE-TS vs. the article's DSDE")

# ---------------- 1) INPUTS (sidebar)
with st.sidebar:
    files = sorted(glob.glob("data/*.csv"), key=lambda f: (int(f.split(",")[-1][:-4]), f))
    names = [os.path.basename(f)[:-4] for f in files]
    instance = st.selectbox("Instance (article benchmark)", names, index=names.index("Ca1-2,3,15"))
    budget = st.slider("Evaluation budget", 500, 5000, 2000, step=500)
    seed = st.number_input("Seed", value=0)
    with_de = st.checkbox("Also run our DE without Tabu Search", value=False)
    st.caption("DE-TS = our DE + Tabu Search (proposed). DSDE = the article's algorithm. "
               "On 100-customer instances a run takes about 1.5 minutes.")
    start = st.button("Run")

# ---------------- 2) RUN
if start:
    p = Problem(f"data/{instance}.csv")
    results = {}
    algorithms = {"DE-TS": lambda: hybrid.run(p, budget=budget, hybrid=True, seed=int(seed)),   # proposed
                  "DSDE (article)": lambda: dsde.run(p, budget=budget, seed=int(seed))}      # article
    if with_de:
        algorithms["DE"] = lambda: hybrid.run(p, budget=budget, hybrid=False, seed=int(seed))
    results, seconds = {}, {}
    with st.spinner("Running..."):
        for name, run in algorithms.items():
            t0 = time.time()
            results[name] = run()
            seconds[name] = time.time() - t0
    st.session_state["p"] = p
    st.session_state["results"] = results
    st.session_state["seconds"] = seconds

if "p" not in st.session_state:
    st.info("Choose an instance on the left and press Run.")
    st.stop()
p = st.session_state["p"]
results = st.session_state["results"]
seconds = st.session_state.get("seconds", {})
st.caption(f"{p.name}: {p.n} customers, {p.S} satellites, {p.P} depots")

# ---------------- 3) COMPARISON: hypervolume (both fronts normalized together; higher = better)
fronts = {a: np.array([f for f, _ in arch]) for a, arch in results.items() if arch}
if fronts:
    allF = np.vstack(list(fronts.values()))
    lo, hi = allF.min(axis=0), allF.max(axis=0)
    cols = st.columns(len(results))
    for col, name in zip(cols, results):
        hv = hypervolume((fronts[name] - lo) / np.where(hi > lo, hi - lo, 1)) if name in fronts else 0.0
        col.metric(name, f"HV {hv:.3f}")
        col.caption(f"{len(results[name])} Pareto solutions, {seconds.get(name, 0):.1f} s")
    st.caption("HV (hypervolume) = how much of the objective space the Pareto front covers; higher is better.")

# ---------------- 4) PARETO PLOT
fig, ax = plt.subplots(figsize=(7, 4))
SIZE = {"DSDE (article)": 120, "DE": 70, "DE-TS": 35}      # smaller markers on top: shared points stay visible
for name in ["DSDE (article)", "DE", "DE-TS"]:
    archive = results.get(name)
    if not archive:
        continue
    F = np.array(sorted(f.tolist() for f, _ in archive))
    ax.step(F[:, 0], F[:, 1], where="post", color=COLORS[name], alpha=0.4)
    ax.scatter(F[:, 0], F[:, 1], s=SIZE[name], color=COLORS[name], label=f"{name} ({len(F)} solutions)")
ax.set_xlabel("f1 - dispatch cost ($)")
ax.set_ylabel("f2 - operational cost ($)")
ax.legend()
plot_col, _ = st.columns([3, 2])
plot_col.pyplot(fig)

# ---------------- 5) SOLUTION SELECTION
st.subheader("Solution details")
algo = st.selectbox("Algorithm", [a for a in ["DE-TS", "DSDE (article)", "DE"] if a in results])
archive = sorted(results[algo], key=lambda a: a[0][0])
if not archive:
    st.warning(f"{algo} found no feasible solution in this run. Try another seed or a larger budget.")
    st.stop()
labels = [f"#{i}: f1={f[0]:.2f}, f2={f[1]:.3f}, drones={len(sol)}" for i, (f, sol) in enumerate(archive)]
choice = st.selectbox("Pareto solution", range(len(archive)), format_func=lambda i: labels[i])
f, solution = archive[choice]
info = details(p, solution)

# ---------------- 6) ROUTES: animated simulation, step-by-step story, static map
tab_sim, tab_steps, tab_map = st.tabs(["Simulation", "Step by step", "Route map"])
with tab_map:
    fig, ax = plt.subplots(figsize=(7, 7))
    for d, order in info["truck_routes"]:                                   # 1st echelon: trucks
        pts = np.vstack([p.depots[d], p.sats[order], p.depots[d]])
        ax.plot(pts[:, 0], pts[:, 1], "k--", lw=2, alpha=0.6)
    for k, dr in enumerate(info["drones"]):                                 # 2nd echelon: drones
        pts = np.vstack([p.sats[dr["sat"]], p.customers[dr["route"]], p.sats[dr["end_sat"]]])
        ax.plot(pts[:, 0], pts[:, 1], color=plt.cm.tab20(k % 20), lw=1.3)
    ax.scatter(*p.depots.T, marker="^", s=150, color="tab:red", label="depot", zorder=4)
    ax.scatter(*p.sats.T, marker="s", s=110, color="black", label="satellite", zorder=4)
    ax.scatter(*p.customers[~p.pickup].T, s=30, color="tab:blue", label="delivery customer", zorder=3)
    ax.scatter(*p.customers[p.pickup].T, s=30, color="tab:orange", label="pickup customer", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("km"); ax.set_ylabel("km")
    ax.legend(loc="best", fontsize=8)
    st.pyplot(fig)
    st.caption(f"Dashed black: truck route(s), {info['truck_km']:.2f} km. Coloured lines: drone trips.")
with tab_sim:
    components.html(simulation.html(p, solution), height=700)
with tab_steps:
    st.write("The whole solution as a story, minute by minute.")
    story = [{"time": simulation.clock(t), "vehicle": v, "what happens": txt}
             for t, v, txt in simulation.events(p, simulation.timeline(p, solution))]
    st.dataframe(story, hide_index=True, use_container_width=True, height=400)

# ---------------- 7) ROUTE TABLE
rows = []
for k, dr in enumerate(info["drones"]):
    rows.append({
        "drone": k + 1,
        "launch satellite": dr["sat"],
        "visit order": " -> ".join(str(c) for c in dr["route"]),
        "return satellite": dr["end_sat"],
        "max payload (kg)": round(dr["max_load"], 1),
        "energy (Wh)": round(dr["energy"], 1),
        "late (min)": round(dr["lateness"], 1),
    })
st.dataframe(rows, hide_index=True)
