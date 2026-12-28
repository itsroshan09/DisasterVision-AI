"""Audit paired xBD PNGs and pixel annotations without loading all tiles into RAM."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from xbd import classes

SUFFIXES = {
    "before": ("images", "_pre_disaster.png"),
    "after": ("images", "_post_disaster.png"),
    "footprints": ("labels", "_pre_disaster.json"),
    "damage": ("labels", "_post_disaster.json"),
}


def index(root):
    tiles = defaultdict(dict)
    for key, (folder, suffix) in SUFFIXES.items():
        for path in sorted(root.rglob("*" + suffix)):
            if path.parent.name == folder:
                tiles[(path.parent.parent, path.name[:-len(suffix)])][key] = path
    return tiles


def inspect_png(path):
    with Image.open(path) as im:
        if im.format != "PNG" or im.width > 4096 or im.height > 4096:
            raise ValueError("Expected PNG up to 4096 pixels per side")
        im.verify()
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest()


def bounds(wkt, size):
    # The xBD pixel annotations normally use single-ring building polygons.
    match = re.fullmatch(r"POLYGON\s*\(\s*\(([^()]+)\)\s*\)", wkt.strip(), re.I)
    if not match:
        raise ValueError("Expected single-ring POLYGON")
    points = []
    for pair in match[1].split(","):
        x, y = map(float, pair.split())
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Nonfinite coordinate")
        points.append((x, y))
    if len(points) < 4 or points[0] != points[-1]:
        raise ValueError("Open or short polygon")
    if not sum(x*v-y*u for (x,y),(u,v) in zip(points, points[1:])):
        raise ValueError("Zero area")
    xs, ys = zip(*points)
    left, top = math.floor(min(xs)), math.floor(min(ys))
    right, bottom = math.ceil(max(xs)), math.ceil(max(ys))
    width = min(size[0], right) - max(left, 0)
    height = min(size[1], bottom) - max(top, 0)
    if min(width, height) <= 0:
        raise ValueError("Polygon outside image")
    return min(width, height) >= 3, min(left, top) < 0 or right > size[0] or bottom > size[1]


def inspect_labels(path, size, damage, counts, report):
    with path.open(encoding="utf-8-sig") as f:
        features = json.load(f)["features"]["xy"]
    if not isinstance(features, list):
        raise ValueError("features.xy must be a list")
    for i, feature in enumerate(features):
        try:
            props = feature["properties"]
            if props.get("feature_type", "building") != "building":
                continue
            usable, clipped = bounds(feature["wkt"], size)
            if clipped:
                counts["clipped_polygons"] += 1
            if not damage:
                continue
            label = props.get("subtype")
            if label == "un-classified" or label == "unclassified":
                counts["unclassified"] += 1
            elif label not in classes:
                raise ValueError(f"Unexpected subtype {label!r}")
            elif not usable:
                counts["tiny_boxes"] += 1
            else:
                counts[label] += 1
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            report("error", f"{path.name} feature {i}: {exc}")


def audit(roots, out):
    out.mkdir(parents=True, exist_ok=True)
    totals, groups = {}, defaultdict(Counter)
    seen_names, seen_pixels = {}, {}
    levels = Counter()
    with (out/"issues.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["severity", "split", "tile", "detail"])
        for split, root in roots.items():
            totals[split] = Counter()
            tiles = index(root)
            tile = ""
            def report(level, detail):
                levels[level] += 1
                writer.writerow([level, split, tile, detail])

            if not tiles:
                report("error", f"No matching images or labels under {root}")
            for n, ((folder, tile), paths) in enumerate(tiles.items(), 1):
                if n % 250 == 0:
                    print(f"{split}: {n}/{len(tiles)}", flush=True)
                event = re.sub(r"_\d+$", "", tile)
                counts = Counter(tiles=1)
                if tile in seen_names:
                    report("error", f"Duplicate tile ID, first seen in {seen_names[tile]}")
                seen_names.setdefault(tile, split)
                for key in sorted(SUFFIXES.keys() - paths.keys()):
                    report("warning" if key == "footprints" else "error", f"Missing {key}")
                sizes = {}
                for key in ("before", "after"):
                    if key not in paths:
                        continue
                    try:
                        size, digest = inspect_png(paths[key])
                        sizes[key] = size
                        previous = seen_pixels.setdefault((size,digest), (split,tile,key))
                        if previous != (split,tile,key):
                            report("error" if previous[0] != split else "warning",
                                   f"{key} identical RGB pixels to {'/'.join(previous)}")
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                        report("error", f"{key}: {exc}")
                if len(sizes) == 2:
                    if sizes["before"] != sizes["after"]:
                        report("error", "Mismatched image dimensions")
                    else:
                        counts["matched_pairs"] += 1
                        for key in ("footprints", "damage"):
                            if key in paths:
                                try:
                                    inspect_labels(paths[key], sizes["before"], key=="damage", counts, report)
                                except (OSError, KeyError, TypeError, ValueError) as exc:
                                    report("error", f"{key}: {exc}")
                totals[split].update(counts)
                groups[split,event].update(counts)
            tile = ""
            if not sum(totals[split][k] for k in classes):
                report("error", "No usable classified regions")
            elif split == "train" and any(totals[split][k] < 2 for k in classes):
                report("error", "Java training requires two usable regions per class")

    fields = ["tiles", "matched_pairs", *classes, "unclassified", "tiny_boxes", "clipped_polygons"]
    with (out/"events.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "event", *fields])
        for (split,event), counts in sorted(groups.items()):
            writer.writerow([split, event, *[counts[k] for k in fields]])
    shared = sorted({e for s,e in groups if s=="train"} & {e for s,e in groups if s=="test"})
    result = {"errors": levels["error"], "warnings": levels["warning"],
              "shared_events": shared,
              "splits": {s: {k: c[k] for k in fields} for s,c in totals.items()}}
    (out/"summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train"))
    parser.add_argument("--test", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--out", type=Path, default=Path("data/audit"))
    args = parser.parse_args()
    result = audit({"train": args.train, "test": args.test}, args.out)
    print(json.dumps(result, indent=2))
    print("Reports:", args.out.resolve())
    raise SystemExit(1 if result["errors"] else 0)
