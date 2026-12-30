# Optimal Transportation

Operations Research · Project 1 · Niaz Malek Barmi

## Running Parts D and E(a) through E(d)

The notebook, Python files, CSV results and figures are here. The written report is submitted separately. Keep the notebook and the Python files in the same folder. From that folder, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 transportation.py
python3 -m unittest -v test_transportation
python3 nominal_validation.py
python3 -m jupyter lab OR_Project1.ipynb
```

I used Python 3.11 on macOS. The installation commands above use a local virtual environment. In Jupyter, select the same environment and run the cells in order. The Part D methods and tests only need NumPy.

## Using another basis

I used zero-based pairs in Python. For example, (1, 0) is the route from factory 2 to retailer 1. All three methods accept a list of m + n - 1 basic routes, including the ones with zero shipments. The basic routes have to form a spanning tree and give a feasible plan.

```python
from transportation import initial_plan, revised_simplex, modi, accelerated_modi

C = [[7, 4, 2], [1, 3, 3]]
s = [1, 2]
d = [1, 1, 1]
basis = [(0, 0), (0, 1), (1, 1), (1, 2)]
for solve in (revised_simplex, modi, accelerated_modi):
    result = solve(C, s, d, basis, trace=True)
    print(result.X, result.cost, result.trace)
```

To build a basis from the data, use `X0, basis = initial_plan(C, s, d, "northwest")` or choose `"least_cost"`. I break cost ties in row-major order. Each function works on its own copy of the basis.

## Checking the results

I got a minimum cost of 1060 with both starting methods for the original problem. For the smaller example in D(d), the minimum is 6. Revised simplex and MODI make a zero-length pivot first. Use `block_rows=1` with accelerated MODI to reproduce this first pivot. With the default group size it can choose a different route.

- `X`, `cost` and `basis` give the final plan, cost and basic routes.
- `u` and `v` are the factory and retailer potentials. I set the last retailer potential to zero for revised simplex and the first factory potential to zero for MODI.
- `iterations` counts pivots, including zero-length pivots. With `trace=True` I also keep the entering and leaving routes, step, reduced cost and new cost for each pivot.
- `entries_checked` counts every reduced-cost entry I calculate, including basic entries, any repeated checks and the final pass. `fallbacks` counts how many times I went back to Bland's rule. I used an absolute tolerance of 1e-9.
- I used seed 524 for the tests. I checked 432 small cases by listing the possible integer plans. For these integer supplies and demands, part B(e) tells us that at least one of those plans is optimal.

## Part E(a)

I used CVXPY 1.6.5 and SciPy 1.13.1. SciPy calls HiGHS dual simplex with presolve on. I set both feasibility tolerances to 1e-9. I used the sign convention from B(d) for every set of potentials.

I ran each of the five cases once before timing it. I then measured 31 fresh runs per case, rotating the order. I used the median total wall time in the report. For my functions the total includes getting the initial basis. For CVXPY it includes building the model and calling solve, which also converts the model for HiGHS. I left out imports, the error checks and saving files. The solver's iteration count and my pivot counts come from different implementations.

- `nominal_runs.csv` gives the individual runs. All times are in milliseconds.
- `nominal_results.csv` gives the medians, four errors, costs, shipments and potentials. I took each median separately, so the two component medians may not add up to the median total.
- `nominal_validation.py` and part E(a) of the notebook both repeat the comparison and write these CSVs in the current folder. The saved notebook, CSVs and report use the same measurements. Times may change when you rerun them. To keep the original times, run in a copy of the folder or call `run_validation(output_dir="rerun")` from Python.

## Part E(b)

I kept the measurements in the ZIP so we can see the same numbers in the report and the notebook. In E(b), I set `rerun = False` to read these measurements. Change it to `True` to save a new set of results in the `rerun` folder. To run just E(b) from the terminal in a fresh copy of the project, use

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 scalability.py
python3 plot_scalability.py
python3 -m unittest -v test_scalability
```

The first two Python commands replace the scalability CSVs and figure in the current folder. Keep `scalability.pdf` next to the LaTeX source when you compile the report.

I used Python 3.11.3, NumPy 1.24.3, Matplotlib 3.7.1 and the same CVXPY and SciPy versions as in E(a). I requested one thread for the numerical libraries using the settings above.

I chose sizes 5, 10, 25, 50 and 100 and seeds 524 through 528. To repeat a problem, call `instance(n, seed)`. I used the size as the spawn key of NumPy's seed sequence. I drew W and C from two separate streams, using uniform integers from 0 to 9 and from 1 to 100, respectively. All five methods got the same costs, supplies and demands for a given size and seed.

I ran the methods one at a time. First I tried each one on a separate 3 by 3 problem with seed 0. I left that run out of the results. I rotated the method order for each of the five seeds. The 60-second limit includes setup and optimization. I left out imports, generating the data, the checks and writing the files. For CVXPY the solve time includes converting the model and running HiGHS dual simplex. I used the same tolerances as in E(a).

- `scalability_runs.csv` contains the seed, size, method, status, times in milliseconds, iterations, objective, reference cost, relative error and the four checks for each run.
- `scalability_summary.csv` gives the median and IQR for each time, the iteration count and the relative error, as well as the largest error and the numbers of completed, failed and timed-out runs. For five sorted values the IQR is the fourth minus the second. I left missing results out of the medians and kept the failure counts. If the reference fails, I leave the relative error blank.
- `scalability.pdf` shows the median total times. NW means Northwest Corner and LC means Least Cost. Revised simplex and accelerated MODI both start from NW.

## Part E(c)

To run just this part, use

```sh
python3 procurement.py
python3 -m unittest -v test_procurement
```

I used the balanced table from A(d) for MODI and the original supply inequalities for CVXPY. I used the same solver settings as in E(a).

- In `procurement_results.csv`, I marked the seven prices from the question with `requested=True`. I also kept the other prices where the quantity changes. Each row includes both plans, both costs and the smallest and largest quantities we can buy at that cost. At a tie, the solvers can choose different plans.
- In `procurement_intervals.csv`, I kept the transportation cost and how much we buy on each interval of the plot. Multiply the quantity by the price and add the transportation cost to get the total. At a shared endpoint, either formula gives the same cost.
- `procurement.pdf` shows the cost and how much we buy. Keep both `scalability.pdf` and `procurement.pdf` next to `OR_Project1.tex` when you compile the report.

Running E(c) in the notebook or from the terminal replaces both procurement CSVs and the figure in the current folder.

## Part E(d)

Run `python3 conclusions.py` in a copy of the project folder. I used the nominal data for the path example because I couldn't verify the table in Ford and Fulkerson (1956), https://doi.org/10.1287/mnsc.3.1.24.

I matched the times in `scalability_runs.csv` by size and seed. I divided the median time for MODI with Northwest Corner by the median time for accelerated MODI. I also counted the entries both methods checked for size 100 and seed 524.

I searched for a 5 by 5 example where Least Cost starts lower and takes more pivots. I used seed 549 for this example and kept it separate from E(b). I skipped one warm-up per method, switched the order each time and timed 31 runs per method. I included initialization in the total time and checked both answers against HiGHS. Running the script replaces `initialization_runs.csv`. The notebook reads the saved times unless you set `repeat_example = True`. Times can change when you rerun the code.

The original graph from B(c) is in `routes.pdf`. The two plots in Part E are `scalability.pdf` and `procurement.pdf`.
