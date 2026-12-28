"""Validation-only, class-weighted classifiers on cached Java structural features."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from vote_study import score, write_csv

SEED = 2026


def load(cache, part, hashes):
    path = cache / (part + ".features.tsv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
        raise ValueError("Changed features: " + part)
    a = np.loadtxt(path, delimiter="\t", ndmin=2)
    if a.shape[1] != 11 or not np.isfinite(a).all() or set(a[:, 0]) != {0, 1, 2, 3}:
        raise ValueError("Expected four classes and ten finite features")
    return a[:, 1:], a[:, 0].astype(int)


def models():
    yield "logistic", LogisticRegression(max_iter=1000, random_state=SEED)
    yield "tree", DecisionTreeClassifier(max_depth=12, min_samples_leaf=10, random_state=SEED)
    for depth in (12, 20):
        for leaf in (2, 10):
            yield f"rf_d{depth}_l{leaf}", RandomForestClassifier(
                n_estimators=100, max_depth=depth, min_samples_leaf=leaf, n_jobs=2, random_state=SEED)
    yield "extra", ExtraTreesClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                        n_jobs=2, random_state=SEED)
    yield "hist", HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=SEED)


def evaluate(name, y, p):
    if (p.shape != (len(y), 4) or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError("Invalid class scores")
    best = 1 + p[:, 1:].argmax(axis=1)
    gap = p[np.arange(len(y)), best] - p[:, 0]
    rows = []
    for k in range(37):
        # Zero threshold uses ordinary argmax. Positive thresholds require a minimum gap.
        pred = p.argmax(axis=1) if k == 0 else np.where(gap >= k/35, best, 0)
        m = np.bincount(4*y + pred, minlength=16).reshape(4, 4)
        rows.append(dict(model=name, threshold=k/35, **score(m.tolist())))
    return rows


def select(rows):
    yield dict(policy="argmax", **rows[0])
    for policy, floor in (("best_macro_f1", 0), ("recall_80", .8)):
        candidates = [r for r in rows if r["damage_recall"] >= floor]
        if candidates:
            yield dict(policy=policy, **max(candidates, key=lambda r: (
                r["macro_f1"], -r["false_alarms"], -r["threshold"])))


def run(cache, out):
    hashes = {}
    for line in (cache/"sha256.txt").read_text().splitlines():
        digest, file = line.split("  ", 1)
        hashes[file] = digest
    x, y = load(cache, "fit", hashes)
    v, actual = load(cache, "val", hashes)
    weights = compute_sample_weight("balanced", y)
    scaler = StandardScaler().fit(x)
    out.mkdir(parents=True, exist_ok=False)
    summary, sweep, params = [], [], {}
    with threadpool_limits(limits=2):
        for name, model in models():
            print("Fitting", name, flush=True)
            params[name] = model.get_params()
            model.fit(scaler.transform(x) if name == "logistic" else x, y, sample_weight=weights)
            p = model.predict_proba(scaler.transform(v) if name == "logistic" else v)
            rows = evaluate(name, actual, p)
            np.save(out/(name+".npy"), p, allow_pickle=False)
            sweep.extend(rows)
            summary.extend(select(rows))
            del model
    write_csv(out/"summary.csv", summary)
    write_csv(out/"sweep.csv", sweep)
    config = dict(seed=SEED, validation_only=True, python=platform.python_version(),
                  sklearn=sklearn.__version__, numpy=np.__version__, inputs=hashes,
                  fit_counts=np.bincount(y).tolist(), val_counts=np.bincount(actual).tolist(),
                  weights="inverse class frequency on fit only", scaled=["logistic"],
                  scores="npy in val.tsv order, columns 0..3, uncalibrated",
                  thresholds="argmax then best damage minus no damage >= k/35 for k=1..36",
                  selection="max macro F1 then fewer false alarms then lower threshold; omit infeasible recall_80",
                  models=params)
    (out/"protocol.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print("Completed", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/experiments/m6-features"))
    parser.add_argument("--out", type=Path, default=Path("data/experiments/m6-run-001"))
    run(**vars(parser.parse_args()))
