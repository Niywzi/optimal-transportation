"""Operations Research, Project 1, E(b). Run with python scalability.py."""

import csv
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

from nominal_validation import METHODS, cvxpy_model, solve_reference, residuals
from transportation import initial_plan


SIZES = (5, 10, 25, 50, 100)
SEEDS = range(524, 529)
LIMIT = 60
FIELDS = ("n", "seed", "method", "start", "status", "reason", "setup_ms",
          "solve_ms", "total_ms", "iterations", "cost", "reference_cost",
          "relative_error", "dual_value", "eps_p", "eps_n", "eps_d", "eps_g")


def instance(n, seed):
    # I used two separate streams so the costs don't depend on W.
    rng_w, rng_c = np.random.SeedSequence(seed, spawn_key=(n,)).spawn(2)
    W = np.random.default_rng(rng_w).integers(0, 10, size=(n, n))
    C = np.random.default_rng(rng_c).integers(1, 101, size=(n, n))
    # If we add up the rows and columns of the same matrix, the totals have to match.
    return C.astype(float), W.sum(axis=1).astype(float), W.sum(axis=0).astype(float)


def _solve(data, index):
    C, s, d = data
    _, start, solve = METHODS[index]
    # I timed these two parts separately so we can see how long the first plan takes.
    t0 = perf_counter()
    if solve is None:
        model = cvxpy_model(C, s, d)
        t1 = perf_counter()
        result = solve_reference(model)
    else:
        _, basis = initial_plan(C, s, d, start)
        t1 = perf_counter()
        result = solve(C, s, d, basis)
    t2 = perf_counter()
    timing = dict(setup_ms=1000 * (t1 - t0), solve_ms=1000 * (t2 - t1),
                  total_ms=1000 * (t2 - t0))
    return result, timing


def _worker(pipe):
    # I ran the methods one at a time. This also lets us stop a long solve.
    while True:
        task = pipe.recv()
        if task is None:
            return
        data, index = task
        pipe.send("ready")
        pipe.recv()
        try:
            result, timing = _solve(data, index)
            pipe.send("done")
            errors = residuals(*data, result)
            if not all(0 <= errors[k] <= 1e-8 for k in ("eps_p", "eps_n", "eps_d", "eps_g")):
                raise ArithmeticError("The solution did not pass the checks from E(a).")
            if not np.isclose(result.cost, errors["cost"], atol=1e-8, rtol=0):
                raise ArithmeticError("The cost does not match the shipments.")
            pipe.send(dict(status="ok", iterations=result.iterations, **timing, **errors))
        except Exception as error:
            pipe.send(dict(status="failed", reason=str(error)))


def _start():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(child,), daemon=True)
    worker.start()
    child.close()
    return worker, parent


def _stop(worker, pipe):
    if worker.is_alive():
        worker.terminate()
    worker.join()
    pipe.close()


def _timed_run(pipe, data, index, limit):
    # Sending the data and checking the answer are outside the timer.
    pipe.send((data, index))
    if not pipe.poll(90) or pipe.recv() != "ready":
        raise RuntimeError("The worker could not start.")
    pipe.send("start")
    if not pipe.poll(limit):
        return dict(status="timeout", reason=f"Reached the {limit} s limit")
    message = pipe.recv()
    if message == "done":
        message = pipe.recv()
    if message.get("total_ms", 0) > limit * 1000:
        return dict(status="timeout", reason=f"Reached the {limit} s limit")
    return message


def summarize(rows):
    summary = []
    for n in sorted({r["n"] for r in rows}):
        for name, start, _ in METHODS:
            group = [r for r in rows if (r["n"], r["method"], r["start"]) == (n, name, start)]
            good = [r for r in group if r["status"] == "ok"]
            stats = dict(n=n, method=name, start=start, completed=len(good),
                         timeouts=sum(r["status"] == "timeout" for r in group),
                         failures=sum(r["status"] == "failed" for r in group))
            # I left the missing times blank. A timeout doesn't give us a solution.
            for field in ("setup_ms", "solve_ms", "total_ms", "iterations", "relative_error"):
                values = [float(r[field]) for r in good if r.get(field) not in ("", None)]
                if values:
                    q1, median, q3 = np.percentile(values, [25, 50, 75])
                    stats[field + "_median"] = median
                    stats[field + "_iqr"] = q3 - q1
                else:
                    stats[field + "_median"] = stats[field + "_iqr"] = ""
            errors = [float(r["relative_error"]) for r in good
                      if r.get("relative_error") not in ("", None)]
            stats["max_relative_error"] = max(errors, default="")
            summary.append(stats)
    return summary


def run_scalability(output_dir=".", sizes=SIZES, seeds=SEEDS, limit=LIMIT):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    worker, pipe = _start()
    rows = []
    try:
        # First I tried each method on a separate problem to leave out the first call.
        for index in range(len(METHODS)):
            check = _timed_run(pipe, instance(3, 0), index, LIMIT)
            if check["status"] != "ok":
                raise RuntimeError(check["reason"])
        with (folder / "scalability_runs.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for n in sizes:
                for k, seed in enumerate(seeds):
                    data = instance(n, seed)
                    group = []
                    # Each method gets the same problem. I changed the order for each seed.
                    for j in range(len(METHODS)):
                        index = (j + k) % len(METHODS)
                        name, start, _ = METHODS[index]
                        try:
                            info = _timed_run(pipe, data, index, limit)
                        except (OSError, EOFError, RuntimeError) as error:
                            info = dict(status="failed", reason=repr(error))
                        if info["status"] != "ok":
                            _stop(worker, pipe)
                            worker, pipe = _start()
                        group.append(dict(n=n, seed=seed, method=name, start=start, **info))
                        print(n, seed, name, start, info["status"],
                              round(info.get("total_ms", 0), 3) if info["status"] == "ok"
                              else info["reason"], flush=True)
                    reference = next(r for r in group if r["start"] == "solver")
                    for row in group:
                        if reference["status"] == "ok":
                            ref = reference["cost"]
                            row["reference_cost"] = ref
                            if row["status"] == "ok":
                                row["relative_error"] = abs(row["cost"] - ref) / max(1, abs(ref))
                        writer.writerow(row)
                    file.flush()
                    rows.extend(group)
    finally:
        _stop(worker, pipe)
    summary = summarize(rows)
    with (folder / "scalability_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    return rows, summary


if __name__ == "__main__":
    run_scalability()
