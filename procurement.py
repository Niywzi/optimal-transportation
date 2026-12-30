"""Operations Research, Project 1, E(c). Run with python procurement.py."""

import csv
from pathlib import Path

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np

from nominal_validation import C, d, TOL, residuals
from transportation import initial_plan, modi

PRICES = (5, 10, 15, 20, 25, 30, 40)
capacity = np.array([35, 35, 40])


def solve_modi(p):
    # Here I used the extra row and column from A(d).
    costs = np.zeros((4, 5))
    costs[:3, :4] = C
    costs[3, :4] = p
    supply = np.r_[capacity, d.sum()]
    demand = np.r_[d, capacity.sum()]
    _, basis = initial_plan(costs, supply, demand)
    result = modi(costs, supply, demand, basis)
    checks = residuals(costs, supply, demand, result)
    if max(checks[k] for k in ("eps_p", "eps_n", "eps_d", "eps_g")) > 1e-8:
        raise ArithmeticError(f"Check the MODI solution at p = {p}.")

    # The last entry in row 4 is what we didn't buy.
    return result.X[:3, :4], result.X[3, :4], result.cost


def solve_cvxpy(p):
    # I kept the original upper bounds so we can check the balanced model.
    X = cp.Variable(C.shape, nonneg=True)
    q = cp.Variable(4, nonneg=True)
    constraints = [cp.sum(X, axis=1) <= capacity, cp.sum(X, axis=0) + q == d]
    cost = cp.sum(cp.multiply(C, X)) + p * cp.sum(q)

    def minimize(objective, conditions):
        model = cp.Problem(cp.Minimize(objective), conditions)
        model.solve(solver=cp.SCIPY, scipy_options=dict(
            method="highs-ds", presolve=True, primal_feasibility_tolerance=TOL,
            dual_feasibility_tolerance=TOL))
        if model.status != cp.OPTIMAL:
            raise RuntimeError(f"At p = {p}, HiGHS returned {model.status}.")
        return float(model.value)

    best = minimize(cost, constraints)
    shipments, purchases = X.value.copy(), q.value.copy()

    # I kept the cost fixed to see how little or how much we can buy at this price.
    same_cost = constraints + [cost == best]
    least = minimize(cp.sum(q), same_cost)
    most = -minimize(-cp.sum(q), same_cost)
    return shipments, purchases, best, least, most


def _check(p, X, q, cost):
    np.testing.assert_allclose(X.sum(0) + q, d, atol=1e-8, rtol=0)
    if min(X.min(), q.min(), (capacity - X.sum(1)).min()) < -1e-8:
        raise ArithmeticError("The plan violates a capacity or nonnegativity constraint.")
    np.testing.assert_allclose(np.sum(C * X) + p * q.sum(), cost, atol=1e-8, rtol=0)


def price_intervals():
    # I checked the prices in between too. Otherwise we could miss a change in Q.
    edges = [solve_modi(p)[2] for p in range(max(PRICES) + 1)]
    intervals = []
    for p in range(max(PRICES)):
        X, q, _ = solve_modi(p + 0.5)
        shipping = float(np.sum(C * X))
        Q = float(q.sum())

        # If this plan is optimal at both ends, it works everywhere in between.
        for end in (p, p + 1):
            np.testing.assert_allclose(shipping + end * Q, edges[end], rtol=0, atol=1e-8)
        if intervals and intervals[-1]["quantity"] == Q:
            intervals[-1]["end"] = p + 1
        else:
            intervals.append(dict(start=p, end=p+1, shipping=shipping, quantity=Q))
    return intervals


def _save(file, rows):
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_procurement(output_dir="."):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    intervals = price_intervals()
    changes = {r["start"] for r in intervals[1:]}
    rows = []
    for p in sorted(set(PRICES) | changes):
        X, q, cost = solve_modi(p)
        Y, purchases, best, low, high = solve_cvxpy(p)
        _check(p, X, q, cost)
        _check(p, Y, purchases, best)
        np.testing.assert_allclose(cost, best, rtol=0, atol=1e-8)
        amounts = [r["quantity"] for r in intervals if r["start"] <= p <= r["end"]]
        np.testing.assert_allclose([low, high], [min(amounts), max(amounts)], atol=1e-8, rtol=0)
        row = dict(price=p, requested=p in PRICES, modi_cost=cost, cvxpy_cost=best,
                   modi_quantity=q.sum(), cvxpy_quantity=purchases.sum(),
                   min_quantity=round(low, 8), max_quantity=round(high, 8))
        for name, plan, bought in [("modi", X, q), ("cvxpy", Y, purchases)]:
            for (i, j), x in np.ndenumerate(plan):
                row[f"{name}_x{i+1}{j+1}"] = x
            for j, value in enumerate(bought, 1):
                row[f"{name}_q{j}"] = value
        rows.append(row)
    _save(folder / "procurement_results.csv", rows)
    _save(folder / "procurement_intervals.csv", intervals)
    return rows, intervals


def plot_procurement(rows, intervals, output_dir="."):
    # I drew the whole range at a tie instead of picking just one of the two answers.
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.7, 4.65), sharex=True)
    fig.subplots_adjust(left=.11, right=.985, bottom=.11, top=.93, hspace=.36)
    blue, green, orange = "#23477c", "#007667", "#bd5613"
    for ax, title in zip((top, bottom), ("Minimum total cost", "Units we buy")):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color="#202b39")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce1e6", lw=.65)
        ax.set_xlim(-.4, 40.55)
    for r in intervals:
        p = np.array([r["start"], r["end"]])
        Q = r["quantity"]
        top.plot(p, r["shipping"] + Q * p, lw=2.1, color=blue)
        bottom.plot(p, [Q, Q], lw=2.4, color=green)
    for r in rows:
        p = r["price"]
        if r["max_quantity"] > r["min_quantity"]:
            bottom.vlines(p, r["min_quantity"], r["max_quantity"], color=orange, lw=2.3)
        if r["requested"]:
            top.scatter(p, r["modi_cost"], color=blue, s=42, edgecolors="white", zorder=4)
            for Q in {r["modi_quantity"], r["cvxpy_quantity"]}:
                bottom.scatter(p, Q, color=green, s=42, edgecolors="white", zorder=4)
    top.set_yticks([0, 500, 1000, 1500], ["0", "500", "1,000", "1,500"])
    bottom.set_yticks([15, 40, 70, 95, 125])
    bottom.set_ylim(0, 135)
    bottom.set_xticks(range(0, 41, 5))
    bottom.set_xlabel("Price per unit (p)", labelpad=5)
    bottom.annotate("95 to 125 units at p = 5", xy=(5, 110), xytext=(9, 110),
                    va="center", color=orange, fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=orange, lw=1.1))
    bottom.annotate("15 units for p > 13", xy=(13.2, 15), xytext=(18, 54),
                    va="center", color=green, fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=green, lw=1.1))
    fig.savefig(Path(output_dir) / "procurement.pdf", bbox_inches="tight", pad_inches=.06)
    return fig


if __name__ == "__main__":
    rows, intervals = run_procurement()
    print("Price   Cost   MODI units   CVXPY units   Optimal range")
    for r in rows:
        if r["requested"]:
            print(f"{r['price']:5} {r['modi_cost']:6g} {r['modi_quantity']:12g}"
                  f" {r['cvxpy_quantity']:13g}   {r['min_quantity']:g} to {r['max_quantity']:g}")
    plt.close(plot_procurement(rows, intervals))
