"""Convert local xBD post-event WKT polygons to a tab-separated region manifest."""
import json
import math
import re
import sys
from pathlib import Path

classes = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def boxes(root):
    for path in sorted(root.rglob("*_post_disaster.json")):
        if path.parent.name != "labels":
            continue
        folder = path.parent.parent / "images"
        post = folder / (path.stem + ".png")
        pre = folder / (path.stem.replace("_post_disaster", "_pre_disaster") + ".png")
        if not post.is_file() or not pre.is_file():
            raise FileNotFoundError(f"Missing pair for {path}")
        with path.open(encoding="utf-8") as handle:
            features = json.load(handle)["features"]["xy"]
        for feature in features:
            props = feature["properties"]
            label = props.get("subtype")
            if label not in classes or props.get("feature_type", "building") != "building":
                continue
            points = re.findall(r"([-+.\deE]+)\s+([-+.\deE]+)", feature["wkt"])
            if len(points) < 3:
                continue
            xs, ys = zip(*[(float(x), float(y)) for x, y in points])
            x, y = math.floor(min(xs)), math.floor(min(ys))
            yield pre, post, x, y, math.ceil(max(xs))-x, math.ceil(max(ys))-y, classes.index(label)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as output:
        count = 0
        for row in boxes(root):
            print(*row, sep="\t", file=output)
            count += 1
    if not count:
        raise SystemExit("No labeled buildings found. Check the dataset layout.")
    print(f"Wrote {count} building regions")
