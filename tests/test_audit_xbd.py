"""Small xBD-format fixtures. No dataset download or network required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from audit_xbd import audit, bounds, classes
from xbd import boxes


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.out = base/"reports"
        self.roots = {s: base/s for s in ("train", "test")}
        for i, (s, root) in enumerate(self.roots.items()):
            (root/"images").mkdir(parents=True)
            (root/"labels").mkdir()
            for j, phase in enumerate(("pre", "post")):
                name = f"storm-a_{i:08d}_{phase}_disaster"
                Image.new("RGB", (64,64), (50*i, 90*j, 100)).save(root/"images"/(name+".png"))
                features = []
                for k in range(9):
                    x, y = k%3*15, k//3*15
                    poly = f"POLYGON (({x} {y}, {x+10} {y}, {x+10} {y+10}, {x} {y+10}, {x} {y}))"
                    label = classes[k%4] if k<8 else "un-classified"
                    features.append({"properties":{"subtype":label} if j else {}, "wkt":poly})
                (root/"labels"/(name+".json")).write_text(json.dumps({"features":{"xy":features}}))

    def run_audit(self):
        return audit(self.roots, self.out)

    def test_importer_agreement(self):
        result = self.run_audit()
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["shared_events"], ["storm-a"])
        train = result["splits"]["train"]
        self.assertEqual(train["unclassified"], 1)
        self.assertEqual(sum(train[c] for c in classes), len(list(boxes(self.roots["train"]))))
        self.assertEqual(len((self.out/"events.csv").read_text().splitlines()), 3)

    def test_renamed_duplicate(self):
        src, dst = [next((p/"images").glob("*pre*.png")) for p in self.roots.values()]
        dst.write_bytes(src.read_bytes())
        self.assertEqual(self.run_audit()["errors"], 1)
        self.assertIn("identical RGB", (self.out/"issues.csv").read_text())

    def test_missing_damage_annotation(self):
        next((self.roots["test"]/"labels").glob("*post*")).unlink()
        self.assertGreater(self.run_audit()["errors"], 0)
        self.assertIn("Missing damage", (self.out/"issues.csv").read_text())

    def test_broken_pair(self):
        path = next((self.roots["test"]/"images").glob("*post*"))
        for data in ("mismatch", "corrupt", "missing"):
            with self.subTest(data=data):
                if data=="mismatch":
                    Image.new("RGB", (80,64)).save(path)
                elif data=="corrupt":
                    path.write_bytes(b"broken")
                else:
                    path.unlink()
                self.assertGreater(self.run_audit()["errors"], 0)

    def test_bad_labels(self):
        path = next((self.roots["test"]/"labels").glob("*post*"))
        original = json.loads(path.read_text())
        original["features"]["xy"][0]["properties"]["subtype"] = "unknown"
        original["features"]["xy"][1]["wkt"] = "POLYGON ((1 1,2 2,3 3,1 1))"
        path.write_text(json.dumps(original))
        self.assertEqual(self.run_audit()["errors"], 2)
        path.write_text("{")
        self.assertGreater(self.run_audit()["errors"], 0)

    def test_clipped_and_small_boxes(self):
        self.assertEqual(bounds("POLYGON ((-2 1,1 1,1 8,-2 1))", (64,64)), (False, True))

    def test_empty_input(self):
        self.assertGreater(audit({"test":self.out/"missing"}, self.out)["errors"], 0)


if __name__ == "__main__":
    unittest.main()
