"""Part E(d). Run with python conclusions.py in the project folder."""

import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from nominal_validation import C, s, d, cvxpy_model, solve_reference
from scalability import instance, SIZES, SEEDS
from transportation import initial_plan, modi, accelerated_modi


def check_path():
    # I used the potentials from E(a) to see which routes we can use at zero reduced cost.
    _, basis = initial_plan(C, s, d)
    result = modi(C, s, d, basis)
    u, v = result.u, result.v
    R = C - u[:, None] - v
    X = np.array([[0, 25, 10, 0], [30, 0, 20, 0], [0, 0, 0, 30]], dtype=float)
    before = X.copy()
    assert R.min() >= -1e-9 and np.allclose(R[X > 0], 0)
    # R2 already has enough. For each unit we send there from F3, we can move one from F1 to R3.
    step = min(s[2] - X[2].sum(), X[0, 1], d[2] - X[:, 2].sum())
    X[2, 1] += step
    X[0, 1] -= step
    X[0, 2] += step
    assert X.min() >= 0 and np.allclose(X.sum(1), s) and np.allclose(X.sum(0), d)
    assert np.allclose(R * X, 0)
    assert np.isclose((X * C).sum(), s @ u + d @ v) and np.isclose(result.cost, 1060)
    return before, R, step, X, float(s @ u + d @ v)


def compare_starts(folder=".", repeat=31):
    # I kept this extra example separate from the five seeds in E(b).
    costs, supply, demand = instance(5, 549)
    reference = solve_reference(cvxpy_model(costs, supply, demand)).cost
    starts = ["northwest", "least_cost"]
    rows = []
    for k in range(-1, repeat):
        # I left out the first run and switched the order each time.
        for start in (starts if k % 2 == 0 else starts[::-1]):
            t0 = perf_counter_ns()
            X, basis = initial_plan(costs, supply, demand, start)
            t1 = perf_counter_ns()
            result = modi(costs, supply, demand, basis)
            t2 = perf_counter_ns()
            assert np.isclose(result.cost, reference)
            if k >= 0:
                rows.append(dict(seed=549, n=5, run=k+1, start=start,
                                 initial_cost=float((costs * X).sum()), pivots=result.iterations,
                                 final_cost=result.cost, setup_ms=(t1-t0)/1e6,
                                 solve_ms=(t2-t1)/1e6, total_ms=(t2-t0)/1e6))
    with (Path(folder) / "initialization_runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def compare_times(folder="."):
    with (Path(folder) / "scalability_runs.csv").open(newline="") as file:
        times = {(int(r["n"]), int(r["seed"]), r["method"], r["start"]): float(r["total_ms"])
                 for r in csv.DictReader(file) if r["status"] == "ok"}
    methods = [("MODI", "northwest"), ("MODI", "least_cost"),
               ("Accelerated MODI", "northwest"), ("CVXPY / HiGHS", "solver")]
    table = []
    for n in SIZES:
        # The methods ran in a different order each time, so I matched them by seed.
        groups = [[times[n, seed, method, start] for seed in SEEDS] for method, start in methods]
        nw, lc, fast, solver = map(median, groups)
        wins = sum(b < a for a, b in zip(groups[0], groups[2]))
        table.append((n, nw, lc, fast, solver, nw / fast, wins))
    return table


def count_entries():
    costs, supply, demand = instance(100, 524)
    _, basis = initial_plan(costs, supply, demand)
    a, b = [solve(costs, supply, demand, basis) for solve in (modi, accelerated_modi)]
    assert np.isclose(a.cost, b.cost)
    return [(r.iterations, r.entries_checked, r.fallbacks) for r in (a, b)]


if __name__ == "__main__":
    print("Nominal example", check_path())
    rows = compare_starts()
    for start in ("northwest", "least_cost"):
        group = [r for r in rows if r["start"] == start]
        print(start, group[0], median(r["total_ms"] for r in group))
    for row in compare_times():
        print(row)
    print("Pivots, entries checked and fallbacks", count_entries())
