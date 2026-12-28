import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import learned_roofs as study


class RoofPilot(unittest.TestCase):
    def test_boundary_and_suppression(self):
        boxes = np.array([[0,0,10,10],[0,0,10,10],[20,20,30,30]])
        np.testing.assert_array_equal(study.positives(boxes,[[0,0,5,10]]),[True,True,False])
        np.testing.assert_array_equal(study.suppress(boxes,np.array([.1,.9,.5])),[1,2])

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"images").mkdir()
            (root/"labels").mkdir()
            manifest = root/"tiles.csv"
            manifest.write_text("tile,event,split\ne_1,e,fit\ne_2,e,val\ne_3,e,val\n")
            cfg = dict(tiles=dict(fit=1,val=2),tile_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            (root/"split.json").write_text(json.dumps(cfg))
            fit,val,_ = study.partition(root)
            self.assertFalse(set(fit).intersection(val))
            for i in range(1,4):
                img = np.full((256,256,3),120,np.uint8)
                labels = []
                if i!=3:
                    for x,y,c in [(30,30,230),(180,170,15)]:
                        img[y:y+24,x:x+24] = c
                        wkt = f"POLYGON (({x} {y},{x+24} {y},{x+24} {y+24},{x} {y+24},{x} {y}))"
                        labels.append(dict(properties={},wkt=wkt))
                    img[80:110,120:145] = 240
                    boxes,_ = study.proposals(img)
                    for ref in [[30,30,54,54],[180,170,204,194]]:
                        self.assertTrue(study.positives(boxes,[ref]).any())
                Image.fromarray(img).save(root/"images"/f"e_{i}_pre_disaster.png")
                (root/"labels"/f"e_{i}_pre_disaster.json").write_text(json.dumps(dict(features=dict(xy=labels))))
            best = study.run(root,root,root/"out")
            self.assertEqual(best["tiles"],2)
            self.assertEqual(best["empty_tiles"],1)
            self.assertEqual(best["buildings"],2)
            self.assertTrue((root/"out"/"roof.ubj").is_file())
            manifest.write_text("changed")
            with self.assertRaises(ValueError):
                study.partition(root)


if __name__=="__main__":
    unittest.main()
