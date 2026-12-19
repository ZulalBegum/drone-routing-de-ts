# User interface   ->   run with:  streamlit run app.py
import csv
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
from replicate_table6 import TABLE6           # DSDE solutions printed in the article's Table 6 (15 and 30 customers)

COLORS = {"DE": "tab:green", "DE-TS": "tab:blue", "DSDE (article)": "tab:red"}


@st.cache_data
def published_dsde():
    """The authors' published DSDE results (github.com/Yu970623/DSDE-2EVRPLDTW, Data/DSDE): the non-dominated
    feasible plans of the final population of each of their 12 runs per instance -> {instance: [[f1, f2], ...]}"""
    out = {}
    with open("results/published_dsde.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["instance"], []).append([float(r["f1"]), float(r["f2"])])
    return out


def nondominated(F):
    F = np.unique(np.asarray(F), axis=0)
    return F[[not any(np.all(g <= f) and np.any(g < f) for g in F) for f in F]]

st.set_page_config(page_title="Truck-drone routing", layout="wide")
st.title("Two-Echelon Truck–Drone Routing: the article's DSDE vs. our DE and DE-TS")

# ---------------- 1) INPUTS (sidebar)
with st.sidebar:
    files = sorted(glob.glob("data/*.csv"), key=lambda f: (int(f.split(",")[-1][:-4]), f))
    names = [os.path.basename(f)[:-4] for f in files]
    instance = st.selectbox("Instance (article benchmark)", names, index=names.index("Ca1-2,3,15"))
    budget = st.slider("Evaluation budget", 500, 5000, 2000, step=500)
    seed = st.number_input("Seed", value=0)
    st.caption("Three algorithms run on the same instance, budget and seed: DSDE = the article's algorithm, "
               "DE = our DSDE-inspired DE, DE-TS = our DE + Tabu Search (proposed). "
               "On 100-customer instances a run takes about 2.5 minutes.")
    show_paper = st.checkbox("Show the article's results", value=True,
                             help="Stars: DSDE solutions printed in the article's Table 6 (15 and 30 customers only). "
                                  "Diamonds: the authors' published DSDE results, best plans of their 12 runs.")
    start = st.button("Run")

# ---------------- 2) RUN
if start:
    p = Problem(f"data/{instance}.csv")
    results = {}
    algorithms = {"DSDE (article)": lambda: dsde.run(p, budget=budget, seed=int(seed)),       # article
                  "DE": lambda: hybrid.run(p, budget=budget, hybrid=False, seed=int(seed)),      # our DE
                  "DE-TS": lambda: hybrid.run(p, budget=budget, hybrid=True, seed=int(seed))}    # proposed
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

# ---------------- 4) PARETO PLOT: one line per algorithm (lower-left = better)
STYLE = {"DSDE (article)": dict(ls="--", marker="s", mfc="white", ms=10, lw=2.5),   # dashed, hollow squares
         "DE": dict(ls=":", marker="^", ms=8, lw=2),
         "DE-TS": dict(ls="-", marker="o", ms=6, lw=2)}                              # solid, filled circles
fig, ax = plt.subplots(figsize=(7, 4))
for name in ["DSDE (article)", "DE", "DE-TS"]:
    archive = results.get(name)
    if not archive:
        continue
    pts = sorted((f.tolist(), len(sol)) for f, sol in archive)
    F = np.array([f for f, _ in pts])
    ax.plot(F[:, 0], F[:, 1], color=COLORS[name], label=f"{name}: {len(F)} solutions", **STYLE[name])
    if name != "DE":
        for (f1, f2), drones in pts:                                   # number of drones next to each point
            if name != "DE-TS" and any(np.allclose([f1, f2], g) for g, _ in results.get("DE-TS", [])):
                continue                                               # same plan as DE-TS: label it once
            ax.annotate(f"{drones} drones", (f1, f2), textcoords="offset points", fontsize=7,
                        xytext=(6, 6) if name == "DE-TS" else (6, -12), color=COLORS[name])
if show_paper:
    pub = published_dsde().get(p.name)
    if pub:
        P = nondominated(pub)
        P = P[np.argsort(P[:, 0])]
        ax.plot(P[:, 0], P[:, 1], color="gray", ls="-.", marker="D", ms=6, lw=1.2, alpha=0.8,
                label=f"Authors' published DSDE (best of 12 runs): {len(P)}")
    if p.name in TABLE6:
        T = np.array(TABLE6[p.name])
        ax.scatter(T[:, 0], T[:, 1], marker="*", s=220, color="black", zorder=5,
                   label=f"Article, Table 6 (rounded): {len(T)}")
ax.set_xlabel("f1 - dispatch cost ($)   (more drones -> right)")
ax.set_ylabel("f2 - operational cost ($)")
ax.set_title("Pareto fronts: lower and further left is better", fontsize=10)
ax.margins(x=0.15, y=0.15)
ax.legend(fontsize=8)
plot_col, _ = st.columns([3, 2])
plot_col.pyplot(fig)
st.caption("Each point is one complete route plan. A line connects the plans one algorithm found: "
           "from few drones (cheap to set up, more energy) on the left to many drones (less energy) on the right. "
           "Red = article's DSDE, green = our DE, blue = our DE-TS. Where a line lies lower, that algorithm "
           "found a cheaper plan with the same number of drones.")
if show_paper:
    st.caption("Black stars = DSDE solutions printed in the article's Table 6 (Yu et al. 2027; 15 and 30 customers "
               "only, rounded to 1 decimal). Grey diamonds = the authors' published DSDE results "
               "(github.com/Yu970623/DSDE-2EVRPLDTW, Data/DSDE): the best plans over their 12 runs, so they are not "
               "directly comparable with one run of ours. The article gives no solution points for 50 and 100 "
               "customers (only HV values in its Table A.11, normalized over its own algorithms).")

# ---------------- 5) SOLUTION SELECTION
st.subheader("Solution details")
algo = st.selectbox("Algorithm", [a for a in ["DE-TS", "DE", "DSDE (article)"] if a in results])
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
