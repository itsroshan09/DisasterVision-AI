"""Exploratory leave-one-event-out evaluation on the xBD training partition."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from compare_models import load, select, evaluate, write_csv
from paired_study import manifest
from vote_study import score
from xgb_ablation import DROP, TARGETS


def partitions(events, is_fit):
    for event in sorted(set(events)):
        held = events == event
        yield event, is_fit & ~held, ~is_fit & ~held, held


def choose(y, p, policy):
    candidates = {r["policy"]: r for r in select(evaluate("inner", y, p))}
    # Argmax maximizes recall over this nonnegative threshold grid.
    return candidates.get(policy, candidates["argmax"]), policy not in candidates


def predict(p, threshold):
    if threshold == 0:
        return p.argmax(axis=1)
    best = 1+p[:, 1:].argmax(axis=1)
    return np.where(p[np.arange(len(p)), best]-p[:, 0] >= threshold, best, 0)


def metrics(y, pred):
    matrix = np.bincount(4*y+pred, minlength=16).reshape(4, 4)
    return dict(damaged=int((y != 0).sum()), destroyed=int((y == 3).sum()),
                **score(matrix.tolist()))


def run(cache, split, prior, out):
    if out.exists():
        raise FileExistsError(out)
    proto = json.loads((prior/"protocol.json").read_text(encoding="utf8"))
    if not proto["validation_only"] or proto["xgboost"] != xgb.__version__:
        raise ValueError("Use the matching M6.2 validation run and XGBoost version")
    parts, seen = [], set()
    for part in ("fit", "val"):
        x, y = load(cache, part, proto["inputs"])
        tiles, ids = manifest(split/(part+".tsv"), proto["inputs"][part+".tsv"], y)
        if seen.intersection(tiles):
            raise ValueError("Overlapping partitions")
        seen.update(tiles)
        events = np.array([tile.rsplit("_", 1)[0] for tile in tiles])[ids]
        parts.append((x, y, events, np.full(len(y), part=="fit")))
    x, y, events, is_fit = map(np.concatenate, zip(*parts))
    if len(set(events)) < 2:
        raise ValueError("Need multiple events")
    rows, summary, predictions = [], [], {}
    for name, policy in TARGETS.items():
        cfg = proto["grid"][name]
        for variant, data in (("full", x), ("retained5", np.delete(x, DROP["all_five_added"], axis=1))):
            pred = np.full(len(y), -1, dtype=int)
            group = []
            for event, train, tune, held in partitions(events, is_fit):
                if set(y[train]) != set(range(4)) or set(y[tune]) != set(range(4)):
                    raise ValueError("Insufficient training or tuning classes for "+event)
                print(name, variant, "holding out", event, flush=True)
                dtrain = xgb.DMatrix(data[train], label=y[train], nthread=2,
                                     weight=compute_sample_weight("balanced", y[train]))
                model = xgb.train(cfg["params"], dtrain, num_boost_round=cfg["rounds"])
                def probabilities(mask):
                    return model.predict(xgb.DMatrix(data[mask], nthread=2)).astype(np.float64)
                rule, fallback = choose(y[tune], probabilities(tune), policy)
                pred[held] = predict(probabilities(held), rule["threshold"])
                group.append(dict(model=name, variant=variant, policy=policy, event=event,
                                  fit_n=int(train.sum()), tune_n=int(tune.sum()),
                                  threshold=rule["threshold"], fallback=fallback,
                                  inner_recall=rule["damage_recall"], **metrics(y[held], pred[held])))
            if (pred < 0).any():
                raise ValueError("Incomplete holdout predictions")
            predictions[name+"_"+variant] = pred
            rows.extend(group)
            summary.append(dict(model=name, variant=variant, policy=policy,
                                event_mean_f1=np.mean([r["macro_f1"] for r in group]),
                                event_mean_recall=np.mean([r["damage_recall"] for r in group]),
                                fallbacks=sum(r["fallback"] for r in group), **metrics(y, pred)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"results"
        dest.mkdir()
        write_csv(dest/"events.csv", rows)
        write_csv(dest/"summary.csv", summary)
        np.savez_compressed(dest/"predictions.npz", actual=y, events=events, is_fit=is_fit, **predictions)
        details = dict(training_partition_only=True, inputs=proto["inputs"], xgboost=xgb.__version__,
                       settings={k:proto["grid"][k] for k in TARGETS}, policies=TARGETS,
                       retained5="Java columns 0,2,5,6,9", order="fit.tsv then val.tsv",
                       folds="Fit and tune on respective rows of other events. Evaluate both parts of held event.",
                       fallback="argmax if no threshold reaches 80% inner recall",
                       averaging="macro_f1 pooled across regions; event_mean_f1 equal event weights; four classes, undefined = 0",
                       caveat="Exploratory: architecture and features previously selected using these events.")
        (dest/"protocol.json").write_text(json.dumps(details, indent=2), encoding="utf8")
        dest.rename(out)
    print("Completed", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/experiments/m6-features"))
    p.add_argument("--split", type=Path, default=Path("data/splits/dev2026"))
    p.add_argument("--prior", type=Path, default=Path("data/experiments/m6-run-002"))
    p.add_argument("--out", type=Path, default=Path("data/experiments/m9-run-001"))
    run(**vars(p.parse_args()))
