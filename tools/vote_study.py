"""M5.3: tune the decision margin on M5.2 validation votes only. No training."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("no-damage", "minor-damage", "major-damage", "destroyed")
VOTES = 35


def read_votes(run, split):
    """Check M5.2 hashes and match every prediction to the validation manifest."""
    hashes = {}
    for line in (run / "sha256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    for name in ("val.tsv", "tiles.csv"):
        if hashlib.sha256((split/name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Wrong split or changed file: {name}")
    groups = defaultdict(Counter)
    with (run/"predictions.tsv").open(encoding="utf-8") as p, (split/"val.tsv").open(encoding="utf-8") as v:
        rows = csv.DictReader(p, delimiter="\t")
        for n, (row, box) in enumerate(zip(rows, csv.reader(v, delimiter="\t"), strict=True), 1):
            tile = re.split(r"[/\\]", box[0])[-1].removesuffix("_pre_disaster.png")
            if tile != row["tile"] or box[2:] != [row[k] for k in ("x","y","w","h","actual")]:
                raise ValueError(f"Manifest mismatch at row {n}")
            votes = [int(row[f"votes{i}"]) for i in range(4)]
            actual, natural = int(row["actual"]), int(row["natural"])
            if (min(votes)<0 or sum(votes)!=VOTES or actual not in range(4)
                    or natural not in range(4) or votes.index(max(votes))!=int(row["balanced"])):
                raise ValueError(f"Invalid votes or labels at row {n}")
            best = max(range(1,4), key=votes.__getitem__)
            event = re.sub(r"_\d+$", "", tile)
            groups[event][actual, natural, best, votes[best]-votes[0]] += 1
    if not groups:
        raise ValueError("Empty validation predictions")
    return groups


def matrix(rows, margin):
    result = [[0]*4 for _ in range(4)]
    for (actual,natural,best,gap), count in rows.items():
        predicted = natural if margin is None else (best if gap >= margin else 0)
        result[actual][predicted] += count
    return result


def ratio(a,b):
    return a/b if b else 0.0


def score(m):
    support = list(map(sum,m))
    n = sum(support)
    predicted = list(map(sum,zip(*m)))
    recalls = [ratio(m[i][i],support[i]) for i in range(4)]
    f1 = [ratio(2*m[i][i],support[i]+predicted[i]) for i in range(4)]
    tp = sum(sum(row[1:]) for row in m[1:])
    missed, false = predicted[0]-m[0][0], support[0]-m[0][0]
    return dict(n=n, accuracy=sum(m[i][i] for i in range(4))/n,
                macro_f1=sum(f1)/4, balanced_accuracy=sum(recalls)/4,
                damage_precision=ratio(tp,tp+false), damage_recall=ratio(tp,tp+missed),
                missed_damage=missed, false_alarms=false, alerts=tp+false,
                destroyed_recall=recalls[3], destroyed_f1=f1[3],
                destroyed_missed_as_undamaged=m[3][0])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def study(run, split, out, floor):
    if not 0 <= floor <= 1:
        raise ValueError("Recall floor must be between 0 and 1")
    groups = read_votes(run,split)
    rows = sum(groups.values(),Counter())
    # Strictly positive margin replicates Forest.argmax, which gives ties to class 0.
    for name,margin in [("natural",None),("balanced",1)]:
        m = matrix(rows,margin)
        with (run/"classes.csv").open(encoding="utf-8") as f:
            reference = {r["actual"]:[int(r[k]) for k in
                         ("pred_no_damage","pred_minor","pred_major","pred_destroyed")]
                         for r in csv.DictReader(f) if r["model"]==name}
        if m != [reference[c] for c in LABELS]:
            raise ValueError(f"Could not reproduce {name} confusion matrix")
    sweep = [dict(margin=k, **score(matrix(rows,k))) for k in range(1,VOTES+2)]
    def rank(r):
        return r["macro_f1"], -r["false_alarms"], -r["margin"]
    choices = {"natural":None, "balanced":1, "best_macro_f1":max(sweep,key=rank)["margin"]}
    feasible = [r for r in sweep if r["damage_recall"]>=floor]
    if feasible:
        choices["recall_constrained"] = max(feasible,key=rank)["margin"]
    else:
        print("No tested margin met the specified recall floor.")
    summary, events, details = [], [], []
    for name, k in choices.items():
        m = matrix(rows,k)
        summary.append(dict(policy=name, margin=k, **score(m)))
        for event, subset in sorted(groups.items()):
            em = matrix(subset,k)
            events.append(dict(policy=name,event=event,damaged=sum(map(sum,em[1:])),
                               destroyed=sum(em[3]),**score(em)))
        for i,label in enumerate(LABELS):
            details.append(dict(policy=name,actual=label,**dict(zip(
                ["pred_no_damage","pred_minor","pred_major","pred_destroyed"],m[i]))))
    out.mkdir(parents=True,exist_ok=False)
    for stem,data in [("summary",summary),("sweep",sweep),("events",events),("confusion",details)]:
        write_csv(out/(stem+".csv"),data)
    config = dict(recall_floor=floor,selected_margins=choices,
                  validation_only=True,zero_division=0,
                  predictions_sha256=hashlib.sha256((run/"predictions.tsv").read_bytes()).hexdigest())
    (out/"selection.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    for r in summary:
        print("{policy:20} margin={margin!s:4} macro F1={macro_f1:.4f} damage precision={damage_precision:.4f} recall={damage_recall:.4f} false alarms={false_alarms}".format(**r))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("data/experiments/m5-run-002"))
    parser.add_argument("--split",type=Path,default=Path("data/splits/dev2026"))
    parser.add_argument("--out",type=Path,default=Path("data/experiments/m5-run-003"))
    parser.add_argument("--recall-floor",type=float,default=0.80,
                        help="Exploratory any-damage recall constraint, not an operational target")
    args=parser.parse_args()
    study(args.run,args.split,args.out,args.recall_floor)
