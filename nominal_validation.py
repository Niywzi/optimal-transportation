"""Part E(a). Run this file to repeat the comparison and write both CSV files."""

import csv
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import scipy

from transportation import initial_plan, revised_simplex, modi, accelerated_modi

C = np.array([[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]], dtype=float)
s = np.array([35, 50, 40], dtype=float)
d = np.array([30, 25, 40, 30], dtype=float)
TOL = 1e-9
REPEATS = 31
METHODS = [
    ("Revised simplex", "northwest", revised_simplex),
    ("MODI", "northwest", modi),
    ("MODI", "least_cost", modi),
    ("Accelerated MODI", "northwest", accelerated_modi),
    ("CVXPY / HiGHS", "solver", None),
]


def cvxpy_model(costs, supply, demand):
    # I kept all the supply and demand constraints here, including the last one.
    X = cp.Variable(costs.shape, nonneg=True)
    rows = cp.sum(X, axis=1) == supply
    cols = cp.sum(X, axis=0) == demand
    problem = cp.Problem(cp.Minimize(cp.sum(cp.multiply(costs, X))), [rows, cols])
    return problem, X, rows, cols


def solve_reference(model):
    problem, X, rows, cols = model
    options = dict(method="highs-ds", presolve=True,
                   primal_feasibility_tolerance=TOL, dual_feasibility_tolerance=TOL)
    problem.solve(solver=cp.SCIPY, scipy_options=options, warm_start=False)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"CVXPY returned {problem.status}")
    # I used b - Ax in B(d). CVXPY uses Ax - b here, so we change both signs.
    return SimpleNamespace(X=X.value, u=-rows.dual_value, v=-cols.dual_value,
                           cost=problem.value, iterations=problem.solver_stats.num_iters)


def residuals(costs, supply, demand, result):
    """Evaluate all four errors directly from the returned shipments and potentials."""
    X, u, v = result.X, result.u, result.v
    # The row and column sums give us Ax without storing the whole matrix.
    balance = np.r_[X.sum(axis=1) - supply, X.sum(axis=0) - demand]
    primal = float(np.sum(costs * X))
    dual = float(supply @ u + demand @ v)
    return dict(cost=primal, dual_value=dual,
                eps_p=float(np.max(np.abs(balance))),
                eps_n=float(np.maximum(-X, 0).max()),
                eps_d=float(np.maximum(u[:, None] + v - costs, 0).max()),
                eps_g=abs(primal - dual) / max(1.0, abs(primal), abs(dual)))


def _run_once(method):
    name, start, solve = method
    t0 = perf_counter_ns()
    if solve is None:
        model = cvxpy_model(C, s, d)
        t1 = perf_counter_ns()
        result = solve_reference(model)
    else:
        _, basis = initial_plan(C, s, d, start)
        t1 = perf_counter_ns()
        result = solve(C, s, d, basis)
    t2 = perf_counter_ns()
    # I stopped the timer before checking the solution or saving anything.
    times = dict(setup_ms=(t1 - t0) / 1e6, solve_ms=(t2 - t1) / 1e6,
                 total_ms=(t2 - t0) / 1e6)
    return result, times


def _save(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def run_validation(output_dir=".", repeats=REPEATS):
    if repeats < 1:
        raise ValueError("We need at least one timed run.")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    # I ran each method once before timing it. Each call starts from scratch.
    for method in METHODS:
        _run_once(method)
    trials = []
    answers = {}
    for k in range(repeats):
        # This way we don't always start with the same method.
        first = k % len(METHODS)
        for method in METHODS[first:] + METHODS[:first]:
            name, start, _ = method
            result, times = _run_once(method)
            errors = residuals(C, s, d, result)
            for key in ("eps_p", "eps_n", "eps_d", "eps_g"):
                if not 0 <= errors[key] <= 1e-8:
                    raise ArithmeticError(f"{name}, {start}, {key} = {errors[key]}")
            if not np.isclose(result.cost, errors["cost"], rtol=0, atol=1e-8):
                raise ArithmeticError("The reported cost does not match the shipments.")
            if (name, start) in answers:
                earlier = answers[name, start]
                np.testing.assert_allclose(result.X, earlier.X, atol=1e-8, rtol=0)
                if result.iterations != earlier.iterations:
                    raise ArithmeticError("The iteration count changed between runs.")
            answers[name, start] = result
            trials.append(dict(run=k + 1, method=name, start=start,
                               iterations=result.iterations, **times, **errors))

    reference = answers["CVXPY / HiGHS", "solver"]
    records = []
    for name, start, _ in METHODS:
        result = answers[name, start]
        runs = [r for r in trials if (r["method"], r["start"]) == (name, start)]
        times = {k: float(np.median([r[k] for r in runs]))
                 for k in ("setup_ms", "solve_ms", "total_ms")}
        errors = residuals(C, s, d, result)
        difference = float(np.max(np.abs(result.X - reference.X)))
        row = dict(method=name, start=start, iterations=result.iterations,
                   runs=repeats, **times, **errors, max_abs_X_difference=difference)
        for (i, j), value in np.ndenumerate(result.X):
            row[f"x{i+1}{j+1}"] = float(value)
        for letter, values in (("u", result.u), ("v", result.v)):
            for index, value in enumerate(values, 1):
                row[f"{letter}{index}"] = float(value)
        records.append(row)
    _save(folder / "nominal_results.csv", records)
    _save(folder / "nominal_runs.csv", trials)
    return records, answers


if __name__ == "__main__":
    print(f"CVXPY {cp.__version__}, SciPy {scipy.__version__}, HiGHS dual simplex")
    records, answers = run_validation()
    for row in records:
        print(f"{row['method']:18} {row['start']:11} cost = {row['cost']:g}, "
              f"iterations = {row['iterations']}, median = {row['total_ms']:.3f} ms")
        print(answers[row["method"], row["start"]].X)
