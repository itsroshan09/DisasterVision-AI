import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import test_xgb_study as fixture
import paired_study as study
import xgb_ablation


class Paired(unittest.TestCase):
    def test_pairing_and_strata(self):
        a = np.array([np.eye(4, dtype=int), np.ones((4,4), dtype=int)])
        b = a[::-1]
        pairs = [("a","b")]
        for tiles, other in [(["fire_1","fire_2"], a), (["fire_1","storm_2"], b)]:
            rows, _ = study.intervals(tiles, {"a": a, "b": other}, pairs, 100)
            self.assertTrue(all(r["low95_pp"] == r["high95_pp"] == 0 for r in rows))
        rows, _ = study.intervals(["fire_1","fire_2"], {"a": a, "b": b}, pairs, 100)
        self.assertLess(rows[0]["low95_pp"], 0)
        self.assertGreater(rows[0]["high95_pp"], 0)

    def test_pipeline(self):
        data = fixture.XgbStudy()
        self.addCleanup(data.doCleanups)
        data.setUp()
        root = data.root
        val = root/"val.tsv"
        val.write_text("".join(f"C:\\images\\storm_{i//4}_pre_disaster.png\tpost\t0\t0\t8\t8\t{y}\n"
                               for i,y in enumerate(data.y)))
        data.hashes["val.tsv"] = hashlib.sha256(val.read_bytes()).hexdigest()
        (root/"sha256.txt").write_text("".join(f"{h}  {n}\n" for n,h in data.hashes.items()))
        (root/"protocol.json").write_text(json.dumps(dict(inputs=data.hashes, validation_only=True)))
        for name in ("m6-features","m6-run-001"):
            d = root/name
            d.mkdir()
            for f in list(root.glob("*.*")):
                (d/f.name).write_bytes(f.read_bytes())
        fixture.run(root, root, root/"m6-run-002")
        xgb_ablation.run(root, root/"m6-run-002", root/"m6-run-003")
        study.run(root, root, root/"results")
        with (root/"results"/"paired.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 24)
        with self.assertRaises(ValueError):
            study.manifest(val, "wrong", data.y)


if __name__ == "__main__":
    unittest.main()
