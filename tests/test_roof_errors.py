import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import roof_errors as study


class Errors(unittest.TestCase):
    def test_assignment(self):
        box = [0,0,10,10]
        iou, found, used = study.geometry([box,box],[box])
        self.assertEqual(found.sum(),1)
        labels = [study.category(hit,best) for hit,best in zip(used,iou.max(axis=1))]
        self.assertCountEqual(labels,["matched","assignment_conflict"])
        self.assertEqual(study.category(False,.25),"iou_25_to_50")
        self.assertEqual(study.geometry([], [box])[1].sum(),0)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"labels").mkdir()
            manifest = root/"tiles.csv"
            manifest.write_text("tile,event,split\ne_1,e,val\ne_2,e,val\ne_3,e,val\n")
            prior = root/"prior"
            prior.mkdir()
            cfg = dict(validation_only=True,tile_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            (prior/"protocol.json").write_text(json.dumps(cfg))
            (prior/"boxes.tsv").write_text("e_1\t40\t40\t5,5,15,15\ne_2\t40\t40\t1,1,8,8\ne_3\t40\t40\n")
            rows = prior/"tiles.csv"
            rows.write_text("tile,iou,buildings,candidates,matched\ne_1,0.5,1,1,0\ne_2,0.5,0,1,0\ne_3,0.5,1,0,0\n")
            f = dict(properties={},wkt="POLYGON ((0 0,20 0,20 20,0 20,0 0))")
            for i in range(1,4):
                (root/"labels"/f"e_{i}_pre_disaster.json").write_text(json.dumps(dict(features=dict(xy=[] if i==2 else [f]))))
            study.run(root,root,prior,root/"out")
            self.assertEqual(study.read(root/"out"/"scales.csv")[-1]["matched"],"1")
            self.assertEqual(json.loads((root/"out"/"protocol.json").read_text())["recall_upper_bound"],.5)
            rows.write_text(rows.read_text().replace("e_1,0.5,1,1,0","e_1,0.5,1,1,1"))
            with self.assertRaises(ValueError):
                study.run(root,root,prior,root/"bad")


if __name__=="__main__":
    unittest.main()
