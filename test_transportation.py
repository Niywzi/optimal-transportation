"""Run with python -m unittest -v test_transportation."""

import unittest
from itertools import product
import numpy as np

from transportation import initial_plan, revised_simplex, modi, accelerated_modi

methods = (revised_simplex, modi, accelerated_modi)
C = np.array([[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]])
s = np.array([35, 50, 40])
d = np.array([30, 25, 40, 30])


class TransportationTests(unittest.TestCase):
    def check_solution(self, costs, supply, demand, result):
        # First I checked the original constraints, including the last demand.
        X = result.X
        np.testing.assert_allclose(X.sum(axis=1), supply, atol=1e-8, rtol=0)
        np.testing.assert_allclose(X.sum(axis=0), demand, atol=1e-8, rtol=0)
        self.assertGreaterEqual(X.min(), -1e-9)
        self.assertAlmostEqual(np.sum(costs * X), result.cost)

        # Here we can use the dual to check the answer independently.
        R = costs - result.u[:, None] - result.v
        self.assertGreaterEqual(R.min(), -1e-8)
        self.assertAlmostEqual(result.u @ supply + result.v @ demand, result.cost)
        np.testing.assert_allclose(R * X, 0, atol=1e-8)
        m, n = X.shape
        self.assertEqual(len(result.basis), m + n - 1)
        mask = np.zeros_like(X, dtype=bool)
        A = np.zeros((m + n, len(result.basis)))
        for k, (i, j) in enumerate(result.basis):
            mask[i, j] = True
            A[i, k] = A[m + j, k] = 1
        self.assertEqual(np.linalg.matrix_rank(A[:-1]), m + n - 1)
        np.testing.assert_allclose(X[~mask], 0, atol=1e-8)
        np.testing.assert_allclose(R[mask], 0, atol=1e-8)
        self.assertGreaterEqual(result.entries_checked, X.size)

    def test_both_starts(self):
        expected = [[0, 15, 20, 0], [30, 0, 20, 0], [0, 10, 0, 30]]
        for start, cost in (("northwest", 1210), ("least_cost", 1110)):
            X, basis = initial_plan(C, s, d, start)
            self.assertEqual(np.sum(X * C), cost)
            before = basis.copy()
            for solve in methods:
                result = solve(C, s, d, basis, trace=True)
                self.check_solution(C, s, d, result)
                self.assertEqual(result.cost, 1060)
                np.testing.assert_array_equal(result.X, expected)
                self.assertEqual(basis, before)
                self.assertEqual(result.iterations, len(result.trace))
                # If we already know the optimal basis, we should stop immediately.
                again = solve(C, s, d, result.basis)
                self.assertEqual(again.iterations, 0)
                self.assertEqual(again.entries_checked, C.size)

    def test_hand_calculations(self):
        _, basis = initial_plan(C, s, d)
        for solve in (revised_simplex, modi):
            result = solve(C, s, d, basis[::-1], trace=True)
            steps = [(p["entering"], p["leaving"], p["step"], p["cost"]) for p in result.trace]
            self.assertEqual(steps, [((1, 0), (1, 1), 20, 1110),
                                     ((0, 2), (0, 0), 10, 1090),
                                     ((2, 1), (2, 2), 10, 1060)])
            self.assertEqual(result.entries_checked, 48)
        fast = accelerated_modi(C, s, d, basis)
        self.assertEqual(fast.entries_checked, 32)

    def test_zero_step_and_tie(self):
        costs = np.array([[7, 4, 2], [1, 3, 3]])
        supply, demand = [1, 2], [1, 1, 1]
        X, basis = initial_plan(costs, supply, demand)
        self.assertIn((0, 1), basis)
        self.assertEqual(X[0, 1], 0)
        for solve in methods:
            result = solve(costs, supply, demand, basis[::-1], trace=True)
            self.check_solution(costs, supply, demand, result)
            self.assertEqual(result.cost, 6)
            if solve != accelerated_modi:
                self.assertEqual([p["step"] for p in result.trace], [0, 1])
                self.assertEqual([p["leaving"] for p in result.trace], [(0, 1), (0, 0)])
        # One row per block makes the fast version propose x13 first too.
        fast = accelerated_modi(costs, supply, demand, basis, block_rows=1, trace=True)
        self.assertEqual(fast.fallbacks, 1)
        self.assertEqual(fast.trace[0]["step"], 0)
        self.assertEqual(fast.trace[0]["cost"], 13)
        self.assertEqual(fast.cost, 6)

    def test_first_block_has_no_improving_route(self):
        _, basis = initial_plan(C, s, d)
        result = accelerated_modi(C, s, d, basis, block_rows=1, trace=True)
        self.assertEqual(result.trace[0]["entering"], (1, 0))
        self.check_solution(C, s, d, result)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            initial_plan(C, s, d + 1)
        with self.assertRaises(ValueError):
            initial_plan(C, [-1, 50, 76], d)
        with self.assertRaises(ValueError):
            initial_plan(C, s, d, "unknown")
        for solve in methods:
            for bad in ([(0, 0), (0, 1)], [(0, 0), (0, 1), (0, 1)],
                        [(0, 0), (0, 1), (2, 0)], [(0, 0), (0, 1), (1, 1)]):
                # The last tree would need a negative amount at (0, 1).
                with self.assertRaises(ValueError):
                    solve(np.ones((2, 2)), [1, 2], [2, 1], bad)
            with self.assertRaises(ValueError):
                solve(np.ones((2, 3)), [1, 2], [1, 1, 1],
                      [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_enumeration(self):
        # With two factories the first row determines the second one.
        rng = np.random.default_rng(524)
        for demand in product(range(3), repeat=3):
            demand = np.array(demand)
            for a in range(demand.sum() + 1):
                supply = [a, demand.sum() - a]
                plans = []
                for row in product(*(range(v + 1) for v in demand)):
                    if sum(row) == a:
                        plans.append(np.array([row, demand - row]))
                for _ in range(4):
                    costs = rng.integers(-4, 10, size=(2, 3))
                    best = min(np.sum(costs * X) for X in plans)
                    for start in ("northwest", "least_cost"):
                        _, basis = initial_plan(costs, supply, demand, start)
                        for solve in methods:
                            result = solve(costs, supply, demand, basis)
                            self.assertEqual(result.cost, best)

    def test_small_balanced_problems(self):
        rng = np.random.default_rng(524)
        for m, n in [(1, 1), (1, 5), (4, 1), (2, 3), (3, 5), (6, 4), (7, 7)]:
            for k in range(7):
                W = rng.integers(0, 5, (m, n)).astype(float)
                if k == 0:
                    W[:] = 0
                elif k == 1:
                    W[0, :] = W[:, -1] = 0
                elif k == 2:
                    W /= 10
                supply, demand = W.sum(1), W.sum(0)
                costs = rng.integers(-2, 20, size=W.shape) / 3
                if k == 3:
                    costs[:] = 2
                for start in ("northwest", "least_cost"):
                    _, basis = initial_plan(costs, supply, demand, start)
                    for solve in methods:
                        result = solve(costs, supply, demand, basis)
                        self.check_solution(costs, supply, demand, result)


if __name__ == "__main__":
    unittest.main()
