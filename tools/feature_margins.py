"""M5.5. Exploratory validation tuning and paired comparisons at M5.4 margins."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from vote_study import LABELS, VOTES, score, write_csv

MODELS = ("base", "structural")
FIXED = (1, 3, 15)
KEYS = ("macro_f1", "damage_precision", "damage_recall", "destroyed_f1")


def load(run, split):
    hashes = {}
    for line in (run / "sha256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    for path in (run/"votes.tsv", split/"val.tsv", split/"tiles.csv", split/"fit.tsv", split/"split.json"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"Digest mismatch for {path}")
    tiles, labels, votes = {}, [], []
    with (run/"votes.tsv").open(encoding="utf8") as f, (split/"val.tsv").open(encoding="utf8") as v:
        rows = csv.reader(f, delimiter="\t")
        header = ["val_row_1based", "actual"] + [f"{s}{i}" for s in ("base","struct") for i in range(4)]
        if next(rows, None) != header:
            raise ValueError("Unexpected votes header")
        for i, (row, box) in enumerate(zip(rows, csv.reader(v, delimiter="\t"), strict=True), 1):
            idx, y, *values = map(int, row)
            if (idx != i or y not in range(4) or len(box) != 7 or y != int(box[6])
                    or len(values) != 8 or min(values) < 0
                    or sum(values[:4]) != VOTES or sum(values[4:]) != VOTES):
                raise ValueError(f"Invalid validation record {i}")
            tile = re.split(r"[/\\]", box[0])[-1].removesuffix("_pre_disaster.png")
            labels.append((tiles.setdefault(tile, len(tiles)), y))
            votes.append(values)
    if not labels:
        raise ValueError("Empty validation data")
    return list(tiles), np.array(labels), np.array(votes).reshape(-1, 2, 4), hashes["votes.tsv"]


def counts(labels, votes, ntiles, margin):
    best = votes[:, 1:].argmax(axis=1) + 1
    gap = votes[np.arange(len(best)), best] - votes[:, 0]
    pred = np.where(gap >= margin, best, 0)
    keys = labels[:, 0]*16 + labels[:, 1]*4 + pred
    return np.bincount(keys, minlength=ntiles*16).reshape(ntiles, 4, 4)


def bootstrap(tiles, fixed, repeats, seed):
    # Resample whole annotated tiles within each event, paired across both models.
    rng = np.random.default_rng(seed)
    groups = {}
    for i, tile in enumerate(tiles):
        groups.setdefault(tile.rsplit("_", 1)[0], []).append(i)
    result = []
    for k in FIXED:
        a, b = (fixed[name, k] for name in MODELS)
        def delta(x, y):
            left, right = score(x.tolist()), score(y.tolist())
            return [right[key]-left[key] for key in KEYS]
        estimate = delta(a.sum(0), b.sum(0))
        samples = []
        for _ in range(repeats):
            idx = np.concatenate([rng.choice(g, len(g)) for g in groups.values()])
            samples.append(delta(a[idx].sum(0), b[idx].sum(0)))
        low, high = np.percentile(samples, [2.5, 97.5], axis=0)
        for j, key in enumerate(KEYS):
            result.append(dict(margin=k, metric=key, structural_minus_base=estimate[j],
                               low95=low[j], high95=high[j]))
    return result


def study(run, split, out, repeats=2000, seed=2026):
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    tiles, labels, votes, digest = load(run, split)
    with (run/"classes.csv").open(encoding="utf8") as f:
        ref = {(r["model"], r["actual"]): [int(r[key]) for key in
               ("pred_no_damage","pred_minor","pred_major","pred_destroyed")] for r in csv.DictReader(f)}
    sweep, summary, fixed = [], [], {}
    for j, model in enumerate(MODELS):
        rows = []
        for k in range(1, VOTES+2):
            m = counts(labels, votes[:, j], len(tiles), k)
            total = m.sum(0).tolist()
            if k in FIXED:
                if total != [ref[f"{model}_{k}", name] for name in LABELS]:
                    raise ValueError(f"Control mismatch for {model} margin {k}")
                fixed[model, k] = m
            rows.append(dict(model=model, margin=k, **score(total)))
        sweep.extend(rows)
        for policy, floor in (("best_macro_f1", 0), ("recall_80", .8)):
            eligible = [r for r in rows if r["damage_recall"] >= floor]
            if not eligible:
                print(model, policy, "infeasible")
                continue
            winner = max(eligible, key=lambda r: (r["macro_f1"], -r["false_alarms"], -r["margin"]))
            summary.append(dict(policy=policy, **winner))
            print(model, policy, "margin", winner["margin"], "macro F1", round(winner["macro_f1"], 5))
    intervals = bootstrap(tiles, fixed, repeats, seed)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"summary.csv", summary)
    write_csv(out/"sweep.csv", sweep)
    write_csv(out/"paired.csv", intervals)
    config = dict(validation_only=True, seed=seed, bootstrap_repeats=repeats,
                  annotated_tiles=len(tiles), regions=len(labels), votes_sha256=digest,
                  resampling="paired tiles within event, fixed models and margins, percentile 95%",
                  selection="maximize macro F1, then fewer false alarms, then smaller margin",
                  recall_80="any damage recall >= 0.80", zero_division=0)
    (out/"protocol.json").write_text(json.dumps(config, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("data/experiments/m5-run-004"))
    p.add_argument("--split", type=Path, default=Path("data/splits/dev2026"))
    p.add_argument("--out", type=Path, default=Path("data/experiments/m5-run-005"))
    study(**vars(p.parse_args()))
