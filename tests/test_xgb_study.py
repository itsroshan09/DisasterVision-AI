import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from xgb_study import BASE, controls, evaluate, run, select, write_csv


class XgbStudy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.y = np.tile(np.arange(4), 20)
        self.x = np.random.default_rng(9).normal(size=(len(self.y), 10))
        self.x[:, 0] = self.y
        self.hashes = {}
        for part in ("fit", "val"):
            path = self.root/(part+".features.tsv")
            np.savetxt(path, np.column_stack((self.y, self.x)), delimiter="\t")
            self.hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.root/"sha256.txt").write_text("".join(f"{h}  {n}\n" for n,h in self.hashes.items()))
        (self.root/"protocol.json").write_text(json.dumps(dict(inputs=self.hashes, validation_only=True)))
        rows = []
        for name in BASE:
            scores = np.eye(4)[self.y]
            np.save(self.root/(name+".npy"), scores)
            rows.extend(select(evaluate(name, self.y, scores)))
        write_csv(self.root/"summary.csv", rows)

    def test_mismatched_control(self):
        np.save(self.root/"hist.npy", np.eye(4)[np.array([0,2,1,3])[self.y]])
        with self.assertRaisesRegex(ValueError, "M6.1 mismatch"):
            controls(self.root, self.hashes, self.y)

    def test_grid_and_reload(self):
        out = self.root/"results"
        run(self.root, self.root, out)
        with (out/"sweep.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 4*37)
        paths = list(out.glob("*.ubj"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            model = xgb.Booster(params={"nthread": 2})
            model.load_model(str(path))
            np.testing.assert_array_equal(model.predict(xgb.DMatrix(self.x, nthread=2)),
                                          np.load(path.with_suffix(".npy")))
        with self.assertRaises(FileExistsError):
            run(self.root, self.root, out)


if __name__ == "__main__":
    unittest.main()
