import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import event_holdout as study


class Holdout(unittest.TestCase):
    def test_isolation(self):
        events = np.array(["a","b","c"]*2)
        fit = np.arange(6)<3
        counts = np.zeros(6)
        for event, train, tune, held in study.partitions(events, fit):
            np.testing.assert_array_equal(train, (events!=event)&fit)
            np.testing.assert_array_equal(tune, (events!=event)&~fit)
            np.testing.assert_array_equal(held, events==event)
            counts += held
        self.assertTrue((counts==1).all())

    def test_fallback(self):
        rule, fallback = study.choose(np.arange(4), np.eye(4)[[0]*4], "recall_80")
        self.assertTrue(fallback)
        self.assertEqual(rule["threshold"], 0)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = {}
            rng = np.random.default_rng(2026)
            for part in ("fit","val"):
                y = np.tile(np.arange(4), 12)
                a = root/(part+".features.tsv")
                b = root/(part+".tsv")
                np.savetxt(a, np.column_stack((y, rng.normal(size=(len(y),10)))), delimiter="\t")
                b.write_text("".join(f"event{i//16}_{int(part=='val')}_pre_disaster.png\tpost\t0\t0\t8\t8\t{c}\n"
                                     for i,c in enumerate(y)))
                for path in (a,b):
                    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            cfg = dict(rounds=2, params=dict(objective="multi:softprob", num_class=4, nthread=2))
            proto = dict(validation_only=True, xgboost=study.xgb.__version__, inputs=hashes,
                         grid={k:cfg for k in study.TARGETS})
            (root/"protocol.json").write_text(json.dumps(proto))
            study.run(root,root,root,root/"out")
            with (root/"out"/"events.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertTrue(all(int(r["n"])==32 for r in rows))
            with np.load(root/"out"/"predictions.npz") as data:
                self.assertEqual(len(data["actual"]),96)
                self.assertTrue((data["xgb_d8_r250_full"]>=0).all())


if __name__=="__main__":
    unittest.main()
