import contextlib
import io
import hashlib
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from vote_study import matrix, score, study


class VoteTests(unittest.TestCase):
    def test_m5_balanced(self):
        result=score([[14479,5984,2683,2593],[607,1734,504,341],
                      [337,726,969,309],[230,402,76,1191]])
        self.assertAlmostEqual(result["macro_f1"],0.41470069)
        self.assertAlmostEqual(result["damage_recall"],0.84190681)
        self.assertEqual(result["false_alarms"],11260)
        self.assertEqual(result["missed_damage"],1174)

    def test_margin_boundary(self):
        rows=Counter({(3,0,3,0):1,(1,0,1,1):3})
        self.assertEqual(matrix(rows,1)[3][0],1)
        self.assertEqual(matrix(rows,1)[1][1],3)
        self.assertEqual(matrix(rows,2)[1][0],3)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            (p/"tiles.csv").write_text("tile,event,split\na_1,a,val\n")
            (p/"val.tsv").write_text("a_1_pre_disaster.png\ta_1_post_disaster.png\t1\t2\t3\t4\t3\n")
            (p/"sha256.txt").write_text("".join(hashlib.sha256((p/k).read_bytes()).hexdigest()+"  "+k+"\n" for k in ("val.tsv","tiles.csv")))
            head="tile x y w h actual natural balanced votes0 votes1 votes2 votes3"
            (p/"predictions.tsv").write_text((head+"\na_1 1 2 3 4 3 0 3 5 0 0 30\n").replace(" ","\t"))
            (p/"classes.csv").write_text("model,actual,pred_no_damage,pred_minor,pred_major,pred_destroyed\n"+
                "".join(f"{name},{label},0,0,0,0\n" for name in ("natural","balanced") for label in ("no-damage","minor-damage","major-damage"))+
                "natural,destroyed,1,0,0,0\nbalanced,destroyed,0,0,0,1\n")
            with contextlib.redirect_stdout(io.StringIO()):
                results=study(p,p,p/"out",0.80)
            self.assertEqual(results[-1]["damage_recall"],1)
            self.assertEqual(len((p/"out"/"sweep.csv").read_text().splitlines()),37)
            (p/"val.tsv").write_text("changed")
            with self.assertRaises(ValueError):
                study(p,p,p/"bad",0.80)


if __name__=="__main__":
    unittest.main()
