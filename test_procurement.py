import tempfile
import unittest

import numpy as np

from procurement import run_procurement, solve_cvxpy, solve_modi


class ProcurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.rows, cls.intervals = run_procurement(folder)

    def test_seven_prices(self):
        rows = [r for r in self.rows if r["requested"]]
        self.assertEqual([r["price"] for r in rows], [5, 10, 15, 20, 25, 30, 40])
        for method in ("modi", "cvxpy"):
            np.testing.assert_allclose([r[method + "_cost"] for r in rows],
                                       [625, 960, 1090, 1165, 1240, 1315, 1465])
            np.testing.assert_allclose([r[method + "_quantity"] for r in rows[1:]],
                                       [40, 15, 15, 15, 15, 15])

    def test_plans(self):
        # Here I checked the shipments without the extra row and column.
        for r in self.rows:
            for method in ("modi", "cvxpy"):
                X = np.array([[r[f"{method}_x{i}{j}"] for j in range(1, 5)]
                              for i in range(1, 4)])
                q = np.array([r[f"{method}_q{j}"] for j in range(1, 5)])
                self.assertTrue(np.all(X >= -1e-8) and np.all(q >= -1e-8))
                self.assertTrue(np.all(X.sum(1) <= np.array([35, 35, 40]) + 1e-8))
                np.testing.assert_allclose(X.sum(0) + q, [30, 25, 40, 30])
                self.assertAlmostEqual(q.sum(), r[method + "_quantity"])
                self.assertTrue(r["min_quantity"]-1e-8 <= q.sum() <= r["max_quantity"]+1e-8)

    def test_ties(self):
        # Two different quantities can give us exactly the same cost.
        ranges = {r["price"]: (r["min_quantity"], r["max_quantity"])
                  for r in self.rows if r["min_quantity"] < r["max_quantity"]}
        self.assertEqual(ranges, {5: (95, 125), 6: (70, 95), 8: (60, 70),
                                  9: (40, 60), 11: (30, 40), 13: (15, 30)})

    def test_cost_between_prices(self):
        self.assertEqual([r["quantity"] for r in self.intervals], [125, 95, 70, 60, 40, 30, 15])
        for r in self.intervals:
            p = r["start"] + 0.25
            X, q, cost, low, high = solve_cvxpy(p)
            self.assertAlmostEqual(cost, r["shipping"] + p * r["quantity"])
            self.assertAlmostEqual(low, high)
            self.assertAlmostEqual(q.sum(), r["quantity"])
        for solve in (solve_modi, solve_cvxpy):
            _, q, cost, *_ = solve(80)
            self.assertAlmostEqual(q.sum(), 15)
            self.assertAlmostEqual(cost, 865 + 15 * 80)


if __name__ == "__main__":
    unittest.main()
