# DE + Tabu Search for Two-Echelon Truck–Drone Routing (2E-VRPLDTW)

ENS001 – Application Development for Optimization

This project solves the problem of the article

> F. Yu, C. Li, Q. Chen, Y. Li, Y. Chen, X. Yang (2027). *Multi-objective two-echelon vehicle-drone routing with
> load-dependent drone under pickup delivery time windows.* Transportation Research Part E, 217, 105195.

with our own method, **DE-TS**: a Differential Evolution inspired by the article's DSDE, combined with a
memory-based Pareto Tabu Search. For comparison it also contains a Python port of the article's own DSDE.

| File | Content |
|---|---|
| `model.py` | The problem: data reading, trucks, drones, energy, objectives, constraints (shared by all methods) |
| `hybrid.py` | **Our method.** `run(p, hybrid=False)` = **DE** (our DSDE-inspired DE), `run(p, hybrid=True)` = **DE-TS** (DE + Pareto Tabu Search, the proposed method) |
| `dsde.py` | The article's **DSDE**, ported from the authors' MATLAB code; used for comparison only |
| `experiment.py` | Benchmark experiment for DE, DE-TS and DSDE → `results/` |
| `results/published_dsde.csv` | The authors' published DSDE results (best plans of each of their runs), shown in the user interface |
| `replicate_table6.py` | Compares our results with the DSDE solutions printed in the article's Table 6 |
| `app.py` | Streamlit user interface: runs the article's DSDE, our DE and our DE-TS side by side (HV, Pareto fronts), animated route simulation, step-by-step story, route map |
| `simulation.py` | What every truck and drone is doing at every minute (same timing rules as `model.py`); the animation |
| `data/` | The article's 60 benchmark instances (Ca1–Ca5), from the authors' repository |
| `dev/` | 12 Cb instances (same authors' second benchmark set), used only for tuning |
| `tests/` | Model and algorithm tests |

## The problem

- **1st echelon:** trucks carry delivery parcels from a depot to satellites.
- **2nd echelon:** drones leave a satellite, serve customers inside their **time windows**, and return to the
  satellite **nearest to their last customer**. Half of the customers are **deliveries**, half are **pickups**.
- Drone power depends on the payload: `P = (5 + load)^1.5 · C` (W). A drone that arrives early **hovers**.

| | |
|---|---|
| **f1 – dispatch cost** | 12.5 $ per truck + 3.36 $ per drone trip |
| **f2 – operational cost** | 0.1286 $/km for trucks + 0.001 $/Wh for drones |
| Constraints | drone payload ≤ 10 kg, drone energy ≤ 550 Wh, truck capacity 100 kg, time windows |

Parameters follow the article and the authors' public code (https://github.com/Yu970623/DSDE-2EVRPLDTW).
**Model check:** for instance Ca1-2,3,15 our evaluation gives exactly the objective values of the authors'
reference solution, (25.94, 1.611); the article's Table 6 reports [25.9, 1.6] (`tests/test_model.py`).

## Our method (`hybrid.py`)

### DE – a DSDE-inspired Differential Evolution

**Taken from the article's DSDE:** decision-space niche constrained dominance (DSDN-CDP: dominance only counts
between solutions closer than a niche radius in decision space, with the article's radius schedule), dynamic
constraint tolerance ε for time-window violations, the elite-guided / elite-attracted operator, DE mutation
V = X_i + F (X_r1 − X_r2) ("DE/current/1": the base is the individual itself) with CR = 1 and F = 0.5,
population 20.

**Different from DSDE:**
- **Encoding:** one random key per customer for its satellite and one for its visiting order, plus satellite
  open/close keys and one gene that trades drones against energy (DSDE uses only 10 strategy weights).
- **Decoding:** customers are inserted where the extra energy is smallest (cheapest feasible insertion), with the
  **real** time windows and the real truck arrival times (DSDE widens the windows for 80 % of the run).
- Payload and battery limits are always respected while routes are built.

### DE-TS – DE + Pareto Tabu Search (proposed method)

Every 5 generations a Pareto Tabu Search starts from the two extreme solutions of the archive (lowest f1,
lowest f2):
- Moves: swap order in a trip, relocate a customer, exchange customers, merge two trips, give a customer its own
  drone, launch a trip from another satellite. Moves breaking the payload or battery limit are rejected.
- **Tabu list:** recently moved customers (pairs) are forbidden for `max(3, min(10, n // 4))` iterations.
- **Aspiration:** a tabu move is allowed if it would enter the Pareto archive.
- **Two objectives:** neighbours are compared with **constrained Pareto dominance**, not one weighted cost.
- Improved routes are encoded back into random keys and replace the worst individual (Lamarckian).
- Tabu Search uses the **same 2000-evaluation budget**; its share shrinks with the problem size (below).

**Tabu budget share by size (tuned, `tune_tabu_share.py`).** With a fixed 50 % share, DE-TS was behind DE on
large instances: the genotype grows with the number of customers (5 + 200 + 1 = 206 numbers for 100 customers)
and DE needs more of the budget for its global search. We therefore tried the shares 50, 40, 30, 20, 10, 5 and
0 % for every size, on **tuning instances that are not used in the experiments** (Cb instances for 15/30
customers, Ca instances with 2,3 and 6,4 depots/satellites for 50/100), 4 seeds each. The rule was fixed
before running: highest mean HV; if a larger share is within 0.005 of the best, take the larger one.

| Customers | 50 % | 40 % | 30 % | 20 % | 10 % | 5 % | 0 % (= DE) | Chosen |
|---|---|---|---|---|---|---|---|---|
| 15  | 0.873 | 0.884 | **0.897** | 0.894 | 0.892 | 0.883 | 0.870 | **30 %** |
| 30  | 0.912 | 0.894 | 0.921 | **0.936** | 0.920 | 0.913 | 0.906 | **20 %** |
| 50  | 0.924 | 0.931 | 0.939 | 0.948 | **0.964** | 0.955 | 0.955 | **10 %** |
| 100 | 0.869 | 0.866 | 0.886 | 0.913 | 0.913 | **0.924** | 0.908 | **5 %** |

(mean HV on the tuning instances; other sizes are interpolated: `TABU_SHARE` in `hybrid.py`). The chosen
setting was then run **once** on the experiment instances (Results).

Other parameter values (Tabu: 10 iterations × 15 neighbours, every 5 generations; decoder: `SHIFT`,
`MAX_WAIT`, `MAX_BIAS`) are reasoned defaults, not tuned one by one. The decoder was developed while
looking at a few of the benchmark instances (Ca1-2,3,15, Ca1-2,3,30, Ca2-3,5,30, Ca3-6,4,15).

## The article's DSDE (`dsde.py`, for comparison)

Ported line by line from the authors' MATLAB code; the authors' code itself is not included here.
Our port returns [25.9, 1.6]; [29.3, 1.6] on Ca1-2,3,15 – the same set as the article's Table 6 (`tests/`).

**Update_time is switched on.** The authors' code widens the time windows during the first 80 % of the budget,
and `DSDE.m` contains a function `Update_time` (lines 108–118) that recomputes the lateness of the stored
solutions every generation – but its two calls (lines 67–68) are commented out. Without them, solutions evaluated
with widened windows keep their old, too optimistic constraint values, and **every plan the published code
reports is late** under the real windows (all 320 of our runs; median total lateness 767 / 1475 / 3027 / 6105 min
for 15 / 30 / 50 / 100 customers). Our port therefore calls `Update_time` as the authors wrote it
(`dsde.run(..., update_time=False)` gives the published behaviour). At the end, the rare plans that are still
late (about 2 %) are dropped; nothing is decoded again and no evaluation is spent.

**Where the authors' code differs from the article text** (the port follows the code):

1. The constraint tolerance ε (Eq. 51) is never active in the code (its condition is always false); instead
   the code widens the time windows during the first 80 % of the budget.
2. Niche radius: scale `D^(1/3)`; `σ` starts at 0 and is set once, when the population has converged.
3. The last front is selected with NSGA-III reference points (the article mentions SPEA2 truncation).
4. CR, F and the polynomial-mutation parameters are drawn at random every generation (article: CR = 1, F = 0.5).
5. Genotype = 10 strategy weights; routes by cheapest insertion, dissolving up to 3 short trips, intra-trip
   relocate local search.
6. The local search does not check the drone payload (such plans are dropped at the end).
7. The published `aimFcn6.m` uses an undefined variable (`All_routes2`); we assume the missing line
   (concatenation of the routes built just before). Its comment says "at most 2" local-search rounds, the code
   uses 3 / 5 / 10; we follow the code (2 rounds reached fewer Table 6 points: 28 instead of 32 of 53).
8. The published `time_violate.m` uses 5 min loading time per parcel; the article's experiments use θ = 0.
9. Cost coefficients: article text 0.01286 $/km and 0.0001 $/Wh; code 0.1286 and 0.001 (these reproduce the
   article's tables).
10. `Update_time` is commented out (see above); a commented alternative ε (`max(con)·η·0.5`) sits next to it.
11. The code outputs the final population; the article describes an external archive as the output.

## Usage

```bash
pip install -r requirements.txt
python hybrid.py "data/Ca1-2,3,15.csv"   # our DE and DE-TS on one instance
python dsde.py "data/Ca1-2,3,15.csv"     # the article's DSDE on one instance
python experiment.py                     # experiments -> results/   (python experiment.py --analyse: tables only)
python replicate_table6.py               # comparison with the article's Table 6 (after experiment.py)
streamlit run app.py                     # user interface (tabs: Simulation / Step by step / Route map)
python -m pytest -q                      # tests
```

From your own code:

```python
from model import Problem, details
import hybrid

p = Problem("data/Ca1-2,3,30.csv")
front = hybrid.run(p, budget=2000, hybrid=True, seed=0)   # [(f, solution), ...], solution = [[satellite, [customers]], ...]
info = details(p, front[0][1])                            # truck routes, drone trips, energy, payload, lateness
```

## Results

All experiments use the article's settings: population 20, **2000 evaluations**, 12 independent runs per instance (as in the article),
on 40 of the article's instances (all 15- and 30-customer instances, 5 with 50 and 5 with 100 customers).
HV = hypervolume, normalized per instance over all runs of the three methods (reference point 1.1, higher is
better). "+/-/=" = number of instances where the first method is significantly better / worse / not different
(Wilcoxon rank-sum test, 0.05), the test the article uses.

| Customers | HV DE | HV DE-TS | HV DSDE (article) | DE-TS vs DE | DE vs DSDE | DE-TS vs DSDE | Time DE / DE-TS / DSDE (s) |
|---|---|---|---|---|---|---|---|
| 15  | 0.877 | **0.915** | 0.519 | **7/0/8** | 14/1/0 | 14/1/0 | 1.3 / 0.8 / 2.8 |
| 30  | 0.959 | **0.973** | 0.649 | 1/0/14 | 15/0/0 | 15/0/0 | 3.6 / 2.5 / 8.3 |
| 50  | 0.952 | **0.959** | 0.719 | 1/0/4 | 5/0/0 | 5/0/0 | 8.2 / 6.7 / 19.1 |
| 100 | **0.915** | 0.914 | 0.513 | 0/1/4 | 5/0/0 | 5/0/0 | 27.9 / 25.1 / 71.1 |

Earlier version with a fixed 50 % Tabu share (for comparison): DE-TS vs DE 4/0/11, 0/0/15, 0/1/4, 0/0/5, and
DE-TS behind DE in mean HV on 30–100 customers. HV values change slightly between versions because the
normalization includes all runs on an instance (now 12 runs; DSDE was rerun with Update_time switched on).

**Comparison with the article's Table 6** (`replicate_table6.py`): DSDE solutions printed in the article that one
of our solutions reaches or beats in both objectives (12 runs, rounded to 1 decimal like the article):

| Customers | DSDE port (`dsde.py`) | Our DE | Our DE-TS |
|---|---|---|---|
| 15 | 30 / 35 | **35 / 35** | **35 / 35** |
| 30 | 35 / 53 | **53 / 53** | **53 / 53** |

**Findings**
- **Our DE and DE-TS beat the article's DSDE** on 39 of 40 instances; on Ca5-2,3,15 DSDE is better. DE and DE-TS both reach all
  88 DSDE solutions printed in the article's Table 6 (12 runs). Reasons: a per-customer encoding gives the search direct control of every
  assignment and visiting order (DSDE steers everything through 10 strategy weights), and routes are built with
  the real time windows and truck arrival times (DSDE's widened windows produce many solutions that turn out
  infeasible).
- **Tabu Search helps, most on small instances:** with the size-dependent share, DE-TS is significantly better
  than DE on 7 of 15 instances with 15 customers, 1 of 15 with 30 and 1 of 5 with 50 customers, and significantly
  worse on 1 of 40 (Ca4-3,5,100) – the hypothesis we started from. On 30 and 50 customers its mean HV is higher
  than DE's; on 100 customers the two are equal (0.914 vs 0.915), so Tabu brings no gain there. A fixed 50 % share was harmful on large instances (it took budget away from DE's global search);
  the tuned shares (30 / 20 / 10 / 5 %) remove this.
- **DE-TS is faster than DE** (1.6× on 15, 1.4× on 30, 1.2× on 50, 1.1× on 100 customers) and about 3 times faster
  than DSDE, because a Tabu move is evaluated without decoding a genotype; with less Tabu on large instances the
  speed-up there is smaller than with the fixed 50 % share (2.4×).
- **Why our DSDE port does not reach all of Table 6** (measured on the 15-customer instances, 8 runs each):

  | DSDE variant | Table 6 (15 customers) |
  |---|---|
  | published code as it is (Update_time commented out) | 0 / 35 (every reported plan is late) |
  | + Update_time switched on (**this repository**) | 30 / 35 |
  | + the article's ε (Eq. 51) made active | 30 / 35 |
  | + the commented alternative ε | 29 / 35 |
  | + local search at most 2 rounds | 31 / 35 (30 customers: 28 / 53, worse) |
  | 12 runs instead of 8 (the article's number of runs; **used in the experiment**) | 30 / 35 (30 customers: 35 / 53) |
  | output final population + archive (as the article describes; not used, the code outputs the population) | 30 / 35 (30 customers: 34 / 53; with 12 runs 39 / 53) |

  The missing points have the same number of drones and about 0.1 $ higher operating cost. With a **10× larger
  budget (20000 evaluations)** the same port reaches all of them (11 / 11 on the 4 instances concerned; 8000:
  7 / 11). So the routes can be built by the port's decoder; it just searches less efficiently within 2000
  evaluations than the code the authors used for their published results (their result files record 2000
  evaluations). Which line differs cannot be seen from the published code.

Per-instance numbers: `results/instances.csv`; every run: `results/runs.csv`; Table 6 per instance:
`results/table6_comparison.csv`; every final front: `results/fronts.pkl`.

**The article's own results in this repository.** `results/published_dsde.csv` holds the authors' published DSDE
results (https://github.com/Yu970623/DSDE-2EVRPLDTW, folder `Data/DSDE`, 60 instances × 12 runs): the feasible,
non-dominated plans of the final population of every run, with f1, f2 and the plan itself
(`satellite:customer-customer-…|…`, 0-based). Every one of these 14 221 plans gives exactly the same f1 and f2 in our
model (`model.py`) and is feasible. The user interface shows them as grey diamonds (best plans over the 12 runs)
and the article's Table 6 points as black stars. For 50 and 100 customers the article gives no solution points:
only HV values per instance (Table A.11) and averages (Table 7). Those HV values are normalized over the
article's six algorithms, so they cannot be compared with ours; the article's average DSDE runtimes are
33.7 / 108.0 / 262.0 / 1189.2 s for 15 / 30 / 50 / 100 customers (MATLAB).
