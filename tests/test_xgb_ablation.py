import csv
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import test_xgb_study as fixture
from xgb_ablation import evaluate, fixed, run


class Ablation(unittest.TestCase):
    def test_scoring_matches_m62(self):
        rng = np.random.default_rng(2026)
        y = np.arange(100) % 4
        p = rng.dirichlet(np.ones(4), len(y))
        p[0] = [.5, .5, 0, 0]
        for row in evaluate("example", y, p):
            for key, value in fixed(y, p, row["threshold"]).items():
                self.assertEqual(row[key], value)

    def test_retraining_and_corrupt_predictions(self):
        data = fixture.XgbStudy()
        self.addCleanup(data.doCleanups)
        data.setUp()
        root = data.root
        prior, out = root/"prior", root/"out"
        fixture.run(root, root, prior)
        run(root, prior, out)
        with (out/"ablation.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        with (out/"importance.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 20)
        for name in ("xgb_d8_r100", "xgb_d8_r250"):
            subset = [r for r in rows if r["model"] == name]
            self.assertEqual(len({r["threshold"] for r in subset}), 1)
            self.assertEqual(len({r["removed"] for r in subset}), 6)
        np.save(prior/"xgb_d8_r250.npy", np.zeros((80, 4)))
        with self.assertRaisesRegex(ValueError, "Checkpoint scores changed"):
            run(root, prior, root/"bad")


if __name__ == "__main__":
    unittest.main()
