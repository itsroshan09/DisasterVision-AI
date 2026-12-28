"""M9.2: compare full models on identical validation buildings with event-excluded tuning."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from event_holdout import TARGETS, choose, load, manifest, metrics, predict, write_csv
from compare_models import evaluate, select


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify(values, reference):
    for key, value in values.items():
        if not np.isclose(value, float(reference[key]), atol=1e-12, rtol=0):
            raise ValueError(f"Cannot reproduce {key} for {reference['model']}")


def matched(y, events, p, held, policy):
    seen = np.full(len(y), -1, dtype=int)
    details = []
    for event in np.unique(events):
        mask = events == event
        if set(y[~mask]) != set(range(4)):
            raise ValueError("Insufficient tuning classes outside " + event)
        rule, fallback = choose(y[~mask], p[~mask], policy)
        seen[mask] = predict(p[mask], rule["threshold"])
        a, b = metrics(y[mask], seen[mask]), metrics(y[mask], held[mask])
        details.append(dict(event=event, n=a["n"], damaged=a["damaged"],
                            seen_threshold=rule["threshold"], seen_fallback=fallback,
                            seen_f1=a["macro_f1"], held_f1=b["macro_f1"],
                            delta_pp=100*(b["macro_f1"]-a["macro_f1"]),
                            seen_recall=a["damage_recall"], held_recall=b["damage_recall"],
                            seen_false=a["false_alarms"], held_false=b["false_alarms"]))
    return seen, details


def run(root, split, out):
    if out.exists():
        raise FileExistsError(out)
    prior, cross = root/"m6-run-002", root/"m9-run-001"
    def protocol(path):
        return json.loads((path/"protocol.json").read_text(encoding="utf8"))
    m6, m9 = protocol(prior), protocol(cross)
    hashes = m6["inputs"]
    if (not m6["validation_only"] or not m9["training_partition_only"]
            or hashes != m9["inputs"] or m9["policies"] != TARGETS
            or any(m9["settings"][k] != m6["grid"][k] for k in TARGETS)):
        raise ValueError("Inconsistent input protocols")
    refs = {(r["model"],r["policy"]):r for r in records(prior/"summary.csv")}
    folds = {(r["model"],r["variant"],r["event"]):r for r in records(cross/"events.csv")}
    labels, names = [], []
    for part in ("fit","val"):
        _, y = load(root/"m6-features", part, hashes)
        tiles, ids = manifest(split/(part+".tsv"), hashes[part+".tsv"], y)
        labels.append(y)
        names.append(np.array([t.rsplit("_",1)[0] for t in tiles])[ids])
    actual, events = np.concatenate(labels), np.concatenate(names)
    val = np.arange(len(actual)) >= len(labels[0])
    y, e = actual[val], events[val]
    if set(e) != set(events):
        raise ValueError("Missing validation event")
    rows, details, sensitivity = [], [], []
    with np.load(cross/"predictions.npz", allow_pickle=False) as data:
        for key, expected in (("actual",actual), ("events",events), ("is_fit",~val)):
            if not np.array_equal(data[key], expected):
                raise ValueError("M9 row mismatch: "+key)
        for model, policy in TARGETS.items():
            pred = {}
            for variant in ("full","retained5"):
                a = data[model+"_"+variant]
                if a.shape != actual.shape or a.dtype.kind not in "iu" or not np.isin(a,range(4)).all():
                    raise ValueError("Invalid predictions")
                for event in np.unique(events):
                    mask = events == event
                    verify(metrics(actual[mask], a[mask]), folds[model,variant,event])
                pred[variant] = a
            p = np.load(prior/(model+".npy"), allow_pickle=False)
            selected = {r["policy"]:r for r in select(evaluate(model,y,p))}[policy]
            verify({k:v for k,v in selected.items() if k not in ("policy","model")}, refs[model,policy])
            held = pred["full"][val]
            seen, parts = matched(y,e,p,held,policy)
            for r in parts:
                source = folds[model,"full",r["event"]]
                details.append(dict(model=model, **r, held_threshold=source["threshold"],
                                    held_fallback=source["fallback"]))
            for label, a in (("seen",seen),("held",held)):
                rows.append(dict(model=model, setting=label,
                                 event_mean_f1=np.mean([r[label+"_f1"] for r in parts]),
                                 **metrics(y,a)))
            # Sensitivity of the original pooled M9 result. No model refitting here.
            for event in ["ALL", *np.unique(events)]:
                mask = events != event
                full, reduced = [metrics(actual[mask],pred[k][mask]) for k in ("full","retained5")]
                sensitivity.append(dict(model=model, omitted=event if event!="ALL" else "none",
                                        n=full["n"], full_f1=full["macro_f1"], retained_f1=reduced["macro_f1"],
                                        gain_pp=100*(full["macro_f1"]-reduced["macro_f1"])))
    rows.append(dict(model="always_no_damage", setting="baseline",
                     event_mean_f1=np.mean([metrics(y[e==k],np.zeros_like(y[e==k]))["macro_f1"]
                                            for k in np.unique(e)]), **metrics(y,np.zeros_like(y))))
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"results"
        dest.mkdir()
        for name, content in (("summary",rows),("events",details),("sensitivity",sensitivity)):
            write_csv(dest/(name+".csv"),content)
        config = dict(inputs=hashes, policies=TARGETS, training_partition_only=True,
                      matched="val rows only. Seen uses all fit events. Held excludes target event from fit.",
                      thresholds="Both tune on other events' val rows. Use argmax if recall floor infeasible.",
                      delta_pp="held minus seen", sensitivity="Remove one event from pooled M9 scoring only.",
                      limitations="Exploratory. Training size and composition change. Prior model selection used all events.")
        (dest/"protocol.json").write_text(json.dumps(config,indent=2),encoding="utf8")
        dest.rename(out)
    print("Completed",out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("data/experiments"))
    p.add_argument("--split",type=Path,default=Path("data/splits/dev2026"))
    p.add_argument("--out",type=Path,default=Path("data/experiments/m9-run-002"))
    run(**vars(p.parse_args()))
