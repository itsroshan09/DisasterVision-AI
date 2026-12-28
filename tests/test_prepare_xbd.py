import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from prepare_xbd import classes, partition, prepare


class Preparation(unittest.TestCase):
    def test_stratified_and_reproducible(self):
        tiles = [f"storm-{i}_{j:08d}" for i in range(2) for j in range(10)]
        mapping = partition(tiles, 2026)
        self.assertEqual(mapping, partition(reversed(tiles), 2026))
        for event in ("storm-0", "storm-1"):
            self.assertEqual(list(mapping.values()).count((event,"val")), 2)

    def test_export_and_reconciliation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("images","labels"):
                (root/folder).mkdir()
            for j in range(5):
                for phase in ("pre","post"):
                    name = f"storm_{j:08d}_{phase}_disaster"
                    Image.new("RGB",(64,64),(j,4,6)).save(root/"images"/(name+".png"))
                items = [{"properties":{"subtype":c},
                          "wkt": "POLYGON ((-1 1,6 1,6 9,-1 1))"} for c in classes]
                (root/"labels"/(name+".json")).write_text(json.dumps({"features":{"xy":items}}))
            counts = dict.fromkeys(classes, 5)
            counts.update(matched_pairs=5,tiny_boxes=0)
            audit = root/"audit.json"
            out = root/"output"
            for total in (5,6):
                counts[classes[0]]=total
                audit.write_text(json.dumps({"errors":0,"splits":{"train":counts}}))
                if total==6:
                    with self.assertRaises(ValueError):
                        prepare(root,audit,out)
                else:
                    self.assertEqual(prepare(root,audit,out)["usable"],20)
            def read(name):
                return [r.split("\t") for r in (out/name).read_text().splitlines()]
            a,b = read("fit.tsv"),read("val.tsv")
            self.assertEqual((len(a),len(b)),(16,4))
            self.assertFalse({r[0] for r in a} & {r[0] for r in b})
            self.assertEqual(a[0][2:6],["0","1","6","8"])
            for ext in ("png","pdf"):
                self.assertGreater((out/("training."+ext)).stat().st_size,1000)


if __name__=="__main__":
    unittest.main()
