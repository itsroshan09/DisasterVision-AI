"""M6.4: exploratory paired tile intervals conditional on validation-selected rules."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from compare_models import evaluate, load, select, SEED, write_csv
from vote_study import score
from xgb_ablation import DROP, TARGETS

KEYS = ("macro_f1", "damage_recall", "damage_precision", "destroyed_f1")
REPEATS = 5000


def manifest(path, digest, actual):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Wrong validation split")
    tiles, ids = {}, []
    with path.open(encoding="utf8") as f:
        for row, y in zip(csv.reader(f, delimiter="\t"), actual, strict=True):
            tile = row[0].replace("\\", "/").split("/")[-1].removesuffix("_pre_disaster.png")
            if int(row[6]) != y or not tile.rsplit("_", 1)[-1].isdigit():
                raise ValueError("Tile or label mismatch")
            ids.append(tiles.setdefault(tile, len(tiles)))
    return list(tiles), np.array(ids)


def tile_counts(p, y, ids, ref):
    rows = select(evaluate(ref["model"], y, p))
    selected = next((r for r in rows if r["policy"] == ref["policy"]), None)
    if selected is None or any(not np.isclose(float(ref[k]), v, atol=1e-12, rtol=0)
                               for k, v in selected.items() if k not in ("model", "policy")):
        raise ValueError("Cannot reproduce " + ref["model"] + " " + ref["policy"])
    t = selected["threshold"]
    best = p[:, 1:].argmax(axis=1)+1
    gap = p[np.arange(len(y)), best]-p[:, 0]
    pred = p.argmax(axis=1) if t == 0 else np.where(gap >= t, best, 0)
    return np.bincount(16*ids+4*y+pred, minlength=16*(1+int(ids.max()))).reshape(-1,4,4)


def intervals(tiles, matrices, pairs, repeats=REPEATS):
    groups = {}
    for i, tile in enumerate(tiles):
        groups.setdefault(tile.rsplit("_", 1)[0], []).append(i)
    rng = np.random.default_rng(SEED)
    # One shared draw per replicate across every model. Keep event tile counts fixed.
    draws = [rng.choice(g, size=(repeats, len(g))) for g in groups.values()]
    indices = np.concatenate(draws, axis=1)
    samples, events = {}, []
    for name, m in matrices.items():
        def metrics(counts):
            s = score(counts.tolist())
            return [s[k] for k in KEYS]
        samples[name] = np.array([metrics(m.sum(0))]+[metrics(m[idx].sum(0)) for idx in indices])
        for event, group in sorted(groups.items()):
            a = m[group].sum(0)
            events.append(dict(model=name, event=event, tiles=len(group), damaged=int(a[1:].sum()),
                               destroyed=int(a[3].sum()), **score(a.tolist())))
    rows = []
    for left, right in pairs:
        diff = samples[left]-samples[right]
        lo, hi = np.percentile(diff[1:], [2.5,97.5], axis=0)
        for j, metric in enumerate(KEYS):
            rows.append(dict(candidate=left, reference=right, metric=metric,
                             delta_pp=100*diff[0,j], low95_pp=100*lo[j], high95_pp=100*hi[j]))
    return rows, events


def run(root, split, out):
    if out.exists():
        raise FileExistsError(out)
    cache = root/"m6-features"
    first, second, third = [root/f"m6-run-00{i}" for i in (1,2,3)]
    def protocol(folder):
        return json.loads((folder/"protocol.json").read_text(encoding="utf8"))
    proto = protocol(second)
    if (proto != protocol(third)["source_protocol"] or proto["inputs"] != protocol(first)["inputs"]
            or not proto["validation_only"] or proto["xgboost"] != xgb.__version__):
        raise ValueError("M6 protocol mismatch")
    x, y = load(cache, "fit", proto["inputs"])
    v, actual = load(cache, "val", proto["inputs"])
    tiles, ids = manifest(split/"val.tsv", proto["inputs"]["val.tsv"], actual)
    with (second/"combined.csv").open(encoding="utf8") as f:
        refs = {(r["model"], r["policy"]): r for r in csv.DictReader(f)}
    with (third/"retuned.csv").open(encoding="utf8") as f:
        reduced = {(r["model"], r["removed"]): r for r in csv.DictReader(f)}
    matrices, pairs, thresholds = {}, [], {}
    for name, policy in TARGETS.items():
        cfg = proto["grid"][name]
        other = "rf_d20_l2" if policy == "best_macro_f1" else "hist"
        for key, folder in ((name, second), (other, first)):
            p = np.load(folder/(key+".npy"), allow_pickle=False)
            ref = refs[key, policy]
            matrices[key] = tile_counts(p, actual, ids, ref)
            thresholds[key] = float(ref["threshold"])
        pairs.append((name, other))
        for group in ("edges", "all_five_added"):
            key = name+"_without_"+group
            print("Reproducing", key, flush=True)
            train = xgb.DMatrix(np.delete(x, DROP[group], axis=1), label=y,
                                weight=compute_sample_weight("balanced", y), nthread=2)
            model = xgb.train(cfg["params"], train, num_boost_round=cfg["rounds"])
            p = model.predict(xgb.DMatrix(np.delete(v, DROP[group], axis=1), nthread=2))
            ref = reduced[name, group]
            matrices[key] = tile_counts(p.astype(np.float64), actual, ids, ref)
            thresholds[key] = float(ref["threshold"])
            pairs.append((name, key))
    print("Resampling", len(tiles), "tiles", flush=True)
    rows, events = intervals(tiles, matrices, pairs)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"paired.csv", rows)
    write_csv(out/"events.csv", events)
    details = dict(validation_only=True, seed=SEED, repeats=REPEATS, annotated_tiles=len(tiles),
                   regions=len(ids), thresholds=thresholds, inputs=proto["inputs"], targets=TARGETS,
                   method="paired percentile 95%, tiles within event, candidate minus reference in percentage points",
                   limitations="Pointwise exploratory intervals. Models and tuned thresholds held fixed. Zero division scores zero.")
    (out/"protocol.json").write_text(json.dumps(details, indent=2), encoding="utf8")
    print("Completed", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/experiments"))
    p.add_argument("--split", type=Path, default=Path("data/splits/dev2026"))
    p.add_argument("--out", type=Path, default=Path("data/experiments/m6-run-004"))
    run(**vars(p.parse_args()))
