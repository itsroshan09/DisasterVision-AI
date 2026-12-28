"""M6.2: validate M6.1 scores and compare four CPU XGBoost configurations."""
import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from compare_models import SEED, evaluate, load, select, write_csv

BASE = ("logistic", "tree", "rf_d12_l2", "rf_d12_l10",
        "rf_d20_l2", "rf_d20_l10", "extra", "hist")


def controls(prior, hashes, actual):
    protocol = json.loads((prior/"protocol.json").read_text(encoding="utf8"))
    if protocol["inputs"] != hashes or not protocol["validation_only"]:
        raise ValueError("M6.1 cache or protocol mismatch")
    with (prior/"summary.csv").open(encoding="utf8", newline="") as file:
        reference = list(csv.DictReader(file))
    rows = []
    for name in BASE:
        scores = np.load(prior/(name+".npy"), allow_pickle=False)
        rows.extend(select(evaluate(name, actual, scores)))
    if len(rows) != len(reference):
        raise ValueError("M6.1 policy count mismatch")
    for row, ref in zip(rows, reference, strict=True):
        for key, value in row.items():
            if isinstance(value, str):
                ok = ref[key] == value
            else:
                ok = abs(float(ref[key]) - value) <= 1e-12
            if not ok:
                raise ValueError(f"M6.1 mismatch for {row['model']} {key}")
    return rows


def run(cache, prior, out):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output path: {out}")
    hashes = {}
    for line in (cache/"sha256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    x, y = load(cache, "fit", hashes)
    v, actual = load(cache, "val", hashes)
    previous = controls(prior, hashes, actual)
    print("Reproduced M6.1 summary from all eight score files.", flush=True)
    params = dict(objective="multi:softprob", num_class=4, tree_method="hist",
                  device="cpu", nthread=2, seed=SEED, eta=0.08, eval_metric="mlogloss")
    summary, sweep, grid = [], [], {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, threadpool_limits(limits=2):
        dest = Path(tmp)/"completed"
        dest.mkdir()
        train = xgb.DMatrix(x, label=y, weight=compute_sample_weight("balanced", y), nthread=2)
        val = xgb.DMatrix(v, nthread=2)
        for depth in (4, 8):
            for rounds in (100, 250):
                name = f"xgb_d{depth}_r{rounds}"
                print("Fitting", name, flush=True)
                config = dict(params, max_depth=depth)
                grid[name] = dict(params=config, rounds=rounds)
                model = xgb.train(config, train, num_boost_round=rounds)
                scores = model.predict(val).astype(np.float64)
                rows = evaluate(name, actual, scores)
                sweep.extend(rows)
                summary.extend(select(rows))
                np.save(dest/(name+".npy"), scores, allow_pickle=False)
                model.save_model(str(dest/(name+".ubj")))
        write_csv(dest/"summary.csv", summary)
        write_csv(dest/"sweep.csv", sweep)
        write_csv(dest/"combined.csv", previous + summary)
        protocol = dict(validation_only=True, inputs=hashes, python=platform.python_version(),
                        numpy=np.__version__, sklearn=sklearn.__version__, xgboost=xgb.__version__,
                        grid=grid, weights="balanced on fit only", controls=list(BASE),
                        fit_counts=np.bincount(y).tolist(), val_counts=np.bincount(actual).tolist(),
                        features="M6 Java structural columns in exported order, no scaling",
                        scores="uncalibrated, val.tsv order, classes 0 through 3",
                        thresholds="argmax plus best damage minus no damage >= k/35, k=1..36",
                        selection="max macro F1 then fewer false alarms then lower threshold; omit infeasible recall_80")
        (dest/"protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")
        dest.rename(out)
    print("Completed", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/experiments/m6-features"))
    p.add_argument("--prior", type=Path, default=Path("data/experiments/m6-run-001"))
    p.add_argument("--out", type=Path, default=Path("data/experiments/m6-run-002"))
    run(**vars(p.parse_args()))
