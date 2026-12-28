import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from feature_margins import counts, bootstrap, FIXED, MODELS


class FeatureMargins(unittest.TestCase):
    def test_ties_and_boundary(self):
        y = np.array([[0, 1], [0, 2], [1, 3]])
        votes = np.array([[15, 15, 3, 2], [5, 14, 14, 2], [14, 2, 2, 17]])
        m = counts(y, votes, 2, 3)
        self.assertEqual(m[0, 1, 0], 1)
        self.assertEqual(m[0, 2, 1], 1)
        self.assertEqual(m[1, 3, 3], 1)
        self.assertEqual(counts(y, votes, 2, 36)[:, :, 0].sum(), 3)

    def test_paired_resampling(self):
        a = np.array([np.eye(4, dtype=int), np.ones((4, 4), dtype=int)])
        fixed = {(name, k): a for k in FIXED for name in MODELS}
        rows = bootstrap(["storm_1", "storm_2"], fixed, 50, 2026)
        self.assertEqual(len(rows), 12)
        for r in rows:
            self.assertEqual((r["low95"], r["high95"]), (0, 0))
        rows = bootstrap(["storm_1", "fire_1"],
                         {(name,k): a if name=="base" else a[::-1]
                          for k in FIXED for name in MODELS}, 50, 2026)
        self.assertTrue(all(r["low95"] == r["high95"] == 0 for r in rows))


if __name__ == "__main__":
    unittest.main()
