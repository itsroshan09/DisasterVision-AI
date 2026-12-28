import json
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import test_xgb_study as fixture
import final_eval as final
import xgb_ablation


class FinalTest(unittest.TestCase):
    def test_complete(self):
        data = fixture.XgbStudy()
        self.addCleanup(data.doCleanups)
        data.setUp()
        root = data.root
        exp = root/"experiments"
        split = root/"splits/dev2026"
        split.mkdir(parents=True)
        manifest = split/"tiles.csv"
        manifest.write_text("tile,event,split\ne_0,e,fit\n")
        sha = final.digest(manifest)
        with (root/"sha256.txt").open("a") as f:
            f.write(sha+"  tiles.csv\n")
        data.hashes["tiles.csv"] = sha
        (root/"protocol.json").write_text(json.dumps(dict(inputs=data.hashes,validation_only=True)))
        exp.mkdir()
        cache = exp/"m6-features"
        cache.mkdir()
        for p in root.glob("*.tsv"):
            shutil.copy(p,cache)
        fixture.run(root,root,exp/"m6-run-002")
        xgb_ablation.run(root,exp/"m6-run-002",exp/"m6-run-003")
        roof = exp/"m8-run-003"
        roof.mkdir()
        cfg = dict(validation_only=True,manifest_sha256=sha,xgboost=final.xgb.__version__,
                   opencv=final.cv2.__version__,selected=dict(cut=.15))
        (roof/"protocol.json").write_text(json.dumps(cfg))
        d = final.xgb.DMatrix(np.ones((10,22)),label=np.arange(10)%2,nthread=2)
        final.xgb.train(dict(objective="binary:logistic",nthread=2),d,2).save_model(str(roof/"roof.ubj"))
        test = root/"raw/test"
        (test/"images").mkdir(parents=True)
        (test/"labels").mkdir()
        features = []
        img = Image.new("RGB",(144,144))
        for i,c in enumerate(final.classes):
            x = 10+i*32
            img.paste("white",(x,20,x+20,40))
            features.append(dict(properties=dict(subtype=c),
                                 wkt=f"POLYGON (({x} 20,{x+20} 20,{x+20} 40,{x} 40,{x} 20))"))
        for when in ("pre","post"):
            stem = "e_1_"+when+"_disaster"
            img.save(test/"images"/(stem+".png"))
            (test/"labels"/(stem+".json")).write_text(json.dumps(dict(features=dict(xy=features))))
        (root/"audit").mkdir()
        info = dict(matched_pairs=1,**dict.fromkeys(final.classes,1))
        (root/"audit/summary.json").write_text(json.dumps(dict(errors=0,splits=dict(test=info))))
        final.run(root)
        out = exp/"m10-run-001"
        self.assertEqual(len(final.read(out/"classification.csv")),5)
        self.assertEqual(len(final.read(out/"localization.csv")),2)
        with self.assertRaises(FileExistsError):
            final.run(root)


if __name__=="__main__":
    unittest.main()
