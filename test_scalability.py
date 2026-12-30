"""Small checks for E(b). Run with python -m unittest -v test_scalability."""

import tempfile
import unittest

import numpy as np
from scalability import METHODS, SEEDS, SIZES, instance, run_scalability, summarize


class ScalabilityTests(unittest.TestCase):
    def test_instances(self):
        for n in SIZES:
            for seed in SEEDS:
                C, s, d = instance(n, seed)
                self.assertEqual(C.shape, (n, n))
                self.assertTrue(np.all((1 <= C) & (C <= 100)))
                self.assertEqual(s.sum(), d.sum())
                for a, b in zip((C, s, d), instance(n, seed)):
                    np.testing.assert_array_equal(a, b)

    def test_summary(self):
        name, start, _ = METHODS[0]
        rows = [dict(n=5, method=name, start=start, status="ok", setup_ms=1,
                     solve_ms=t-1, total_ms=t, iterations=10, relative_error=0)
                for t in (1, 2, 4, 7, 10)]
        stats = summarize(rows)[0]
        self.assertEqual(stats["total_ms_median"], 4)
        self.assertEqual(stats["total_ms_iqr"], 5)
        rows[-1]["status"] = "timeout"
        stats = summarize(rows)[0]
        self.assertEqual(stats["total_ms_median"], 3)
        self.assertEqual(stats["timeouts"], 1)

    def test_small_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            runs, summary = run_scalability(folder, sizes=(5,), seeds=(524,))
            self.assertEqual(len(summary), 5)
            self.assertTrue(all(r["status"] == "ok" for r in runs))
            self.assertTrue(all(r["cost"] == 2963 for r in runs))
            self.assertTrue(all(r["relative_error"] == 0 for r in runs))


if __name__ == "__main__":
    unittest.main()
