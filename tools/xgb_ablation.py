"""M6.3: validation-only permutation importance and retrained group ablations."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from compare_models import SEED, evaluate, load, select, write_csv
from vote_study import score

FEATURES = ("mean_rgb_change", "gray_similarity", "changed_fraction", "gradient_similarity",
            "centered_rms", "brightness_before", "brightness_after", "log_variance_ratio",
            "log_gradient_ratio", "horizontal_edge_change")
DROP = {"rgb_change": [0, 2], "brightness": [5, 6], "gray_structure": [1, 4, 7],
        "edges": [3, 8, 9], "all_five_added": [1, 3, 4, 7, 8]}
TARGETS = {"xgb_d8_r250": "best_macro_f1", "xgb_d8_r100": "recall_80"}
REPEATS = 5


def fixed(y, p, threshold):
    if threshold == 0:
        pred = p.argmax(axis=1)
    else:
        best = p[:, 1:].argmax(axis=1) + 1
        pred = np.where(p[np.arange(len(y)), best] - p[:, 0] >= threshold, best, 0)
    return score(np.bincount(4*y+pred, minlength=16).reshape(4, 4).tolist())


def run(cache, prior, out):
    if out.exists():
        raise FileExistsError(out)
    proto = json.loads((prior/"protocol.json").read_text(encoding="utf8"))
    if not proto["validation_only"] or proto["xgboost"] != xgb.__version__:
        raise ValueError("Use the validation run and matching XGBoost version")
    x, y = load(cache, "fit", proto["inputs"])
    v, actual = load(cache, "val", proto["inputs"])
    weights = compute_sample_weight("balanced", y)
    with (prior/"summary.csv").open(encoding="utf8") as f:
        reference = {(r["model"], r["policy"]): r for r in csv.DictReader(f)}
    ablations, importance, tuned = [], [], []
    with threadpool_limits(limits=2):
        for name, policy in TARGETS.items():
            cfg = proto["grid"][name]
            model = xgb.Booster(params={"nthread": 2})
            model.load_model(str(prior/(name+".ubj")))
            model.set_param({"nthread": 2})

            def predict(data):
                return model.predict(xgb.DMatrix(data, nthread=2)).astype(np.float64)

            p = predict(v)
            if not np.array_equal(p, np.load(prior/(name+".npy"), allow_pickle=False)):
                raise ValueError("Checkpoint scores changed: " + name)
            selected = {r["policy"]: r for r in select(evaluate(name, actual, p))}
            ref = reference[name, policy]
            base = selected[policy]
            for key, value in base.items():
                if key not in ("model", "policy") and not np.isclose(float(ref[key]), value, atol=1e-12, rtol=0):
                    raise ValueError("M6.2 summary mismatch: " + key)
            threshold = base["threshold"]
            print(name, "verified. Permuting columns...", flush=True)
            ablations.append(dict(removed="none", macro_f1_drop=0, **base))
            tuned.append(dict(removed="none", **base))
            rng = np.random.default_rng(SEED)
            orders = [rng.permutation(len(v)) for _ in range(REPEATS)]
            for j, feature in enumerate(FEATURES):
                shuffled = v.copy()
                drops = []
                for order in orders:
                    shuffled[:, j] = v[order, j]
                    drops.append(base["macro_f1"] - fixed(actual, predict(shuffled), threshold)["macro_f1"])
                importance.append(dict(model=name, policy=policy, feature=feature,
                                       mean_drop=float(np.mean(drops)), sd=float(np.std(drops, ddof=1))))
            for group, indices in DROP.items():
                print(name, "retraining without", group, flush=True)
                train = xgb.DMatrix(np.delete(x, indices, axis=1), label=y, weight=weights, nthread=2)
                reduced = xgb.train(cfg["params"], train, num_boost_round=cfg["rounds"])
                scores = reduced.predict(xgb.DMatrix(np.delete(v, indices, axis=1), nthread=2)).astype(np.float64)
                metrics = fixed(actual, scores, threshold)
                ablations.append(dict(removed=group, macro_f1_drop=base["macro_f1"]-metrics["macro_f1"],
                                      policy=policy, model=name, threshold=threshold, **metrics))
                options = {r["policy"]: r for r in select(evaluate(name, actual, scores))}
                if policy in options:
                    tuned.append(dict(removed=group, **options[policy]))
                else:
                    print("No eligible threshold:", name, group, policy)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"results"
        dest.mkdir()
        write_csv(dest/"importance.csv", importance)
        write_csv(dest/"ablation.csv", ablations)
        write_csv(dest/"retuned.csv", tuned)
        details = dict(validation_only=True, seed=SEED, repeats=REPEATS, features=FEATURES,
                       removed_indices=DROP, targets=TARGETS, source_protocol=proto,
                       importance="Global validation column permutation. SD is across shuffles.",
                       ablation="Retrain on fit. Full model threshold fixed. Drop = full minus reduced.",
                       retuned="Exploratory validation reselection. Omit infeasible recall_80 rows.")
        (dest/"protocol.json").write_text(json.dumps(details, indent=2), encoding="utf8")
        dest.rename(out)
    print("Completed", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/experiments/m6-features"))
    parser.add_argument("--prior", type=Path, default=Path("data/experiments/m6-run-002"))
    parser.add_argument("--out", type=Path, default=Path("data/experiments/m6-run-003"))
    run(**vars(parser.parse_args()))
