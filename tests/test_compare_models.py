import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from compare_models import evaluate, select


class Comparison(unittest.TestCase):
    def test_ties_and_all_negative(self):
        p = np.array([[.5,.5,0,0], [0,.5,.5,0], [0,0,1,0], [0,0,0,1]])
        rows = evaluate("fixture", np.arange(4), p)
        self.assertEqual(rows[0]["macro_f1"], 1)
        self.assertEqual(rows[-1]["alerts"], 0)
        self.assertEqual([r["threshold"] for r in select(rows)], [0,0,0])

    def test_infeasible_floor(self):
        rows = evaluate("none", np.arange(4), np.eye(4)[[0]*4])
        self.assertEqual([r["policy"] for r in select(rows)], ["argmax","best_macro_f1"])

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            evaluate("bad", np.arange(4), np.ones((4,4)))


if __name__ == "__main__":
    unittest.main()
