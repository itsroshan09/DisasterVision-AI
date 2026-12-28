"""M8.2: diagnose validation box errors without changing Vision.roofs."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from localization import annotations, write_csv

SCALES = (0.75, 1., 1.25, 1.5, 2.)
CATEGORIES = ("matched", "assignment_conflict", "iou_25_to_50", "iou_under_25", "no_overlap")


def geometry(pred, truth):
    a = np.asarray(pred, dtype=float).reshape(-1, 1, 4)
    b = np.asarray(truth, dtype=float).reshape(1, -1, 4)
    wh = np.minimum(a[:,:,2:], b[:,:,2:])-np.maximum(a[:,:,:2], b[:,:,:2])
    inter = np.maximum(0, wh).prod(axis=2)
    union = (a[:,:,2:]-a[:,:,:2]).prod(axis=2)+(b[:,:,2:]-b[:,:,:2]).prod(axis=2)-inter
    iou = inter/union
    assignment = np.full(len(truth), -1)
    if len(pred) and len(truth):
        assignment = maximum_bipartite_matching(csr_matrix(iou >= .5), perm_type="row")
    used = np.zeros(len(pred), dtype=bool)
    used[assignment[assignment >= 0]] = True
    return iou, assignment >= 0, used


def category(hit, best):
    if hit:
        return "matched"
    if best >= .5:
        return "assignment_conflict"
    if best >= .25:
        return "iou_25_to_50"
    return "iou_under_25" if best > 0 else "no_overlap"


def resize(boxes, scale, w, h):
    a = np.asarray(boxes, dtype=float).reshape(-1, 4)
    mid = (a[:,:2]+a[:,2:])/2
    half = (a[:,2:]-a[:,:2])*scale/2
    return np.column_stack((np.maximum(0,mid-half), np.minimum([w,h],mid+half)))


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def run(train, split, prior, out):
    if out.exists():
        raise FileExistsError(out)
    config = json.loads((prior/"protocol.json").read_text(encoding="utf8"))
    manifest = split/"tiles.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if not config["validation_only"] or config["tile_manifest_sha256"] != digest:
        raise ValueError("Wrong validation split")
    names = [r["tile"] for r in read(manifest) if r["split"]=="val"]
    prior_rows = [r for r in read(prior/"tiles.csv") if float(r["iou"])==.5]
    if not names or len(set(names)) != len(names):
        raise ValueError("Empty or duplicate validation tiles")
    counts = defaultdict(Counter)
    hits = Counter()
    ceiling = 0
    with (prior/"boxes.tsv").open(encoding="utf8") as stream:
        for tile, ref, line in zip(names,prior_rows,stream,strict=True):
            name, width, height, *fields = line.strip().split("\t")
            if name != tile or ref["tile"] != tile:
                raise ValueError("Tile order mismatch")
            w,h = int(width),int(height)
            pred = [list(map(int, f.split(","))) for f in fields]
            if any(not (0 <= l < r <= w and 0 <= t < b <= h) for l,t,r,b in pred):
                raise ValueError("Invalid candidate coordinates")
            truth = annotations(train/"labels"/(tile+"_pre_disaster.json"),w,h)
            iou, found, used = geometry(pred,truth)
            if (len(truth),len(pred),int(found.sum())) != tuple(int(ref[k]) for k in ("buildings","candidates","matched")):
                raise ValueError("Cannot reproduce M8.1 at "+tile)
            ceiling += min(len(truth),len(pred))
            for box, hit, best in zip(truth,found,iou.max(axis=0,initial=0)):
                label = category(hit,best)
                counts["buildings"][label] += 1
                area = (box[2]-box[0])*(box[3]-box[1])
                group = "area_lt_400" if area < 400 else "area_400_to_1599" if area < 1600 else "area_ge_1600"
                counts[group][label] += 1
            counts["candidates"].update(category(hit,best) for hit,best in zip(used,iou.max(axis=1,initial=0)))
            for scale in SCALES:
                hits[scale] += int(found.sum() if scale==1 else geometry(resize(pred,scale,w,h),truth)[1].sum())
    groups = []
    for group,c in counts.items():
        groups.append(dict(group=group,total=c.total(),**{k:c[k] for k in CATEGORIES},
                           match_rate=c["matched"]/max(1,c.total())))
    n, m = counts["buildings"].total(), counts["candidates"].total()
    rows = [dict(scale=s,matched=hits[s],missed=n-hits[s],false_positives=m-hits[s],
                 precision=hits[s]/max(1,m), recall=hits[s]/max(1,n), f1=2*hits[s]/max(1,n+m)) for s in SCALES]
    protocol = dict(validation_only=True, iou=.5, tiles=len(names), tile_manifest_sha256=digest,
                    boxes_sha256=hashlib.sha256((prior/"boxes.tsv").read_bytes()).hexdigest(),
                    max_matches_given_tile_counts=ceiling, recall_upper_bound=ceiling/max(1,n),
                    categories="Matched first, otherwise best IoU in [0.5,1], [0.25,0.5), (0,0.25), or zero.",
                    size="Clipped reference box area in pixels squared. Group counts can depend on matching ties.",
                    scaling="Exploratory uniform center-preserving resize, fractional coordinates clipped to tile.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"results"
        dest.mkdir()
        write_csv(dest/"errors.csv",groups)
        write_csv(dest/"scales.csv",rows)
        (dest/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf8")
        dest.rename(out)
    print(f"Recall upper bound with existing per-tile counts: {protocol['recall_upper_bound']:.2%}")
    print("Completed",out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,default=Path("data/raw/train"))
    p.add_argument("--split",type=Path,default=Path("data/splits/dev2026"))
    p.add_argument("--prior",type=Path,default=Path("data/experiments/m8-run-001"))
    p.add_argument("--out",type=Path,default=Path("data/experiments/m8-run-002"))
    run(**vars(p.parse_args()))
