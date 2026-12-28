"""M8. Pre-disaster building box localization on all validation tiles."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from audit_xbd import bounds
from vote_study import write_csv

THRESHOLDS = (.25, .5, .75)


def annotations(path, width, height):
    boxes = []
    for f in json.loads(path.read_text(encoding="utf8"))["features"]["xy"]:
        if f["properties"].get("feature_type", "building") != "building":
            continue
        wkt = f["wkt"]
        bounds(wkt, (width, height))  # validate geometry, retain even small buildings
        coords = wkt[wkt.rindex("(")+1:wkt.index(")")]
        xs, ys = zip(*(map(float, point.split()) for point in coords.split(",")))
        boxes.append([max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
                      min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))])
    return boxes


def matches(pred, truth):
    if not pred or not truth:
        return [0]*len(THRESHOLDS)
    a = np.asarray(pred)[:, None, :]
    b = np.asarray(truth)[None, :, :]
    overlap = np.maximum(0, np.minimum(a[:,:,2:], b[:,:,2:])-np.maximum(a[:,:,:2], b[:,:,:2]))
    inter = overlap.prod(axis=2)
    union = (a[:,:,2:]-a[:,:,:2]).prod(axis=2)+(b[:,:,2:]-b[:,:,:2]).prod(axis=2)-inter
    iou = inter/union
    return [int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(iou >= t)) >= 0))
            for t in THRESHOLDS]


def aggregate(rows):
    truth = sum(r["buildings"] for r in rows)
    pred = sum(r["candidates"] for r in rows)
    tp = sum(r["matched"] for r in rows)
    return dict(tiles=len(rows), empty_tiles=sum(r["buildings"]==0 for r in rows),
                buildings=truth, candidates=pred, matched=tp, missed=truth-tp,
                false_positives=pred-tp, empty_tile_fp=sum(r["candidates"] for r in rows if not r["buildings"]),
                precision=tp/pred if pred else 0, recall=tp/truth if truth else 0,
                f1=2*tp/(truth+pred) if truth+pred else 0)


def run(train, split, out, classpath):
    if out.exists():
        raise FileExistsError(out)
    config = json.loads((split/"split.json").read_text(encoding="utf8"))
    manifest = split/"tiles.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != config["tile_manifest_sha256"]:
        raise ValueError("Changed tile manifest")
    tiles, seen = {}, set()
    with manifest.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["tile"]
            if name in seen:
                raise ValueError("Duplicate tile: "+name)
            seen.add(name)
            if row["split"] == "val":
                tiles[name] = row["event"]
    if not tiles or len(tiles) != config["tiles"]["val"]:
        raise ValueError("Unexpected validation count")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp)/"completed"
        dest.mkdir()
        names = Path(temp)/"tiles.txt"
        names.write_text("\n".join(tiles), encoding="utf8")
        raw = dest/"boxes.tsv"
        with raw.open("wb") as stream:
            subprocess.run(["java","-Xmx1g","-cp",str(classpath),"RoofCandidates",
                            str(train/"images"),str(names)], stdout=stream, check=True)
        rows = []
        with raw.open(encoding="utf8") as stream:
            for tile, line in zip(tiles,stream,strict=True):
                name, w, h, *fields = line.strip().split("\t")
                if name != tile:
                    raise ValueError("Unexpected detector output")
                pred = [list(map(int, item.split(","))) for item in fields]
                truth = annotations(train/"labels"/(tile+"_pre_disaster.json"),int(w),int(h))
                for t, tp in zip(THRESHOLDS,matches(pred,truth)):
                    rows.append(dict(tile=tile,event=tiles[tile],iou=t,buildings=len(truth),
                                     candidates=len(pred),matched=tp))
        summary, events = [], []
        for t in THRESHOLDS:
            subset = [r for r in rows if r["iou"]==t]
            summary.append(dict(iou=t,**aggregate(subset)))
            for event in sorted(set(tiles.values())):
                events.append(dict(event=event,iou=t,**aggregate([r for r in subset if r["event"]==event])))
        write_csv(dest/"summary.csv",summary)
        write_csv(dest/"events.csv",events)
        write_csv(dest/"tiles.csv",rows)
        protocol = dict(validation_only=True, tile_manifest_sha256=digest, primary_iou=.5,
                        thresholds=THRESHOLDS, detector="Vision.roofs on before image",
                        boxes="tile, width, height, then x1,y1,x2,y2 exclusive right/bottom",
                        reference="all pre-disaster buildings, clipped enclosing pixel boxes",
                        scoring="maximum cardinality one-to-one at IoU >= threshold per tile; pooled counts; zero division = 0")
        (dest/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf8")
        dest.rename(out)
    print("Completed",out)
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,default=Path("data/raw/train"))
    p.add_argument("--split",type=Path,default=Path("data/splits/dev2026"))
    p.add_argument("--out",type=Path,default=Path("data/experiments/m8-run-001"))
    p.add_argument("--classpath",type=Path,default=Path("out"))
    run(**vars(p.parse_args()))
