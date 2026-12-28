import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import matched_events as study
import event_holdout as cross


class Matched(unittest.TestCase):
    def test_target_labels_do_not_set_threshold(self):
        y = np.tile(np.arange(4),3)
        events = np.repeat(["a","b","c"],4)
        p = np.random.default_rng(8).dirichlet(np.ones(4),len(y))
        before = study.matched(y,events,p,y,"best_macro_f1")
        y[:4] = 0
        after = study.matched(y,events,p,y,"best_macro_f1")
        self.assertEqual(before[1][0]["seen_threshold"],after[1][0]["seen_threshold"])
        np.testing.assert_array_equal(before[0][:4],after[0][:4])

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, prior = root/"m6-features", root/"m6-run-002"
            cache.mkdir()
            prior.mkdir()
            hashes = {}
            y = np.tile(np.arange(4),12)
            for part in ("fit","val"):
                a,b = cache/(part+".features.tsv"),root/(part+".tsv")
                np.savetxt(a,np.column_stack([y]*11),delimiter="\t")
                b.write_text("".join(f"event{i//16}_{int(part=='val')}_pre_disaster.png\tpost\t0\t0\t8\t8\t{v}\n"
                                     for i,v in enumerate(y)))
                for path in (a,b):
                    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            cfg = dict(rounds=2,params=dict(objective="multi:softprob",num_class=4,nthread=2))
            proto = dict(validation_only=True,xgboost=cross.xgb.__version__,inputs=hashes,
                         grid={k:cfg for k in study.TARGETS})
            (prior/"protocol.json").write_text(json.dumps(proto))
            rows = []
            for name in study.TARGETS:
                p = np.eye(4)[y]
                np.save(prior/(name+".npy"),p)
                rows.extend(study.select(study.evaluate(name,y,p)))
            study.write_csv(prior/"summary.csv",rows)
            cross.run(cache,root,prior,root/"m9-run-001")
            study.run(root,root,root/"out")
            summary = study.records(root/"out"/"summary.csv")
            self.assertEqual(len(summary),5)
            self.assertTrue(all(int(r["n"])==48 for r in summary))
            self.assertEqual(len(study.records(root/"out"/"sensitivity.csv")),8)
            (root/"val.tsv").write_text("wrong")
            with self.assertRaises(ValueError):
                study.run(root,root,root/"bad")


if __name__=="__main__":
    unittest.main()
