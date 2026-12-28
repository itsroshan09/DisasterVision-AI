import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from localization import matches, run


class Localization(unittest.TestCase):
    def test_one_to_one_and_boundary(self):
        a = [0,0,10,10]
        self.assertEqual(matches([a,a],[a]),[1,1,1])
        self.assertEqual(matches([a],[[0,0,5,10]]),[1,1,0])
        self.assertEqual(matches([a,[0,0,5,10]],[a,[5,0,10,10]])[1],2)
        self.assertEqual(matches([], [a]),[0,0,0])

    def test_java_and_empty_tile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"images").mkdir()
            (root/"labels").mkdir()
            manifest = root/"tiles.csv"
            manifest.write_text("tile,event,split\ne_0,e,fit\ne_1,e,val\ne_2,e,val\n")
            (root/"split.json").write_text(json.dumps(dict(tiles=dict(val=2),
                tile_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
            feature = dict(properties=dict(feature_type="building"),wkt="POLYGON ((20 20,40 20,40 40,20 40,20 20))")
            for name, labels in [("e_1",[feature]),("e_2",[])]:
                img = Image.new("RGB",(96,96))
                img.paste("white",(20,20,40,40))
                img.save(root/"images"/(name+"_pre_disaster.png"))
                (root/"labels"/(name+"_pre_disaster.json")).write_text(json.dumps(dict(features=dict(xy=labels))))
            rows = run(root,root,root/"result","out")
            self.assertEqual(rows[1]["empty_tile_fp"],1)
            self.assertEqual(rows[1]["precision"],.5)
            self.assertEqual(rows[1]["recall"],1)


if __name__=="__main__":
    unittest.main()
