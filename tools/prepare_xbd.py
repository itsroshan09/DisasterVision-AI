"""Generate training-only xBD figures and an event-stratified tile split."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from xbd import boxes, classes

COLORS = ["#23776e", "#e0ab37", "#dc7137", "#a63651"]


def partition(names, seed):
    """Select about 20% per event by stable rank, including empty tiles."""
    groups = defaultdict(list)
    for name in names:
        groups[re.sub(r"_\d+$", "", name)].append(name)
    mapping = {}
    for event, tiles in sorted(groups.items()):
        def rank(name):
            return hashlib.sha256(f"{seed}:{name}".encode()).digest()
        count = min(len(tiles)-1, max(1, round(len(tiles)*0.2)))
        for i, name in enumerate(sorted(tiles, key=rank)):
            mapping[name] = (event, "val" if i < count else "fit")
    return mapping


def figures(folder, by_event, sizes):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    events = sorted(by_event)
    left = [0.0]*len(events)
    for i, label in enumerate(classes):
        values = [100*by_event[k][label]/max(1,by_event[k].total()) for k in events]
        axes[0].barh(events, values, left=left, color=COLORS[i], label=label)
        left = [a+b for a,b in zip(left,values)]
    axes[0].set(xlim=(0,100), xlabel="Usable regions (%)", title="Damage labels by event")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5,-0.13), ncol=2, frameon=False)
    axes[1].hist(sizes, bins=[2**(i/2) for i in range(6,43)], color="#325a85",
                 edgecolor="white")
    axes[1].set(xscale="log", xlabel="Clipped bounding box area (pixels²)",
                ylabel="Regions", title="Building box sizes")
    fig.suptitle("xBD   /   Official training partition", fontsize=17)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"training.png", dpi=220)
    fig.savefig(folder/"training.pdf")
    plt.close(fig)


def prepare(root, audit, out, seed=2026):
    summary = json.loads(audit.read_text(encoding="utf-8"))
    if summary["errors"]:
        raise ValueError("Resolve audit errors first")
    expected = summary["splits"]["train"]
    names = [p.name.removesuffix("_post_disaster.json")
             for p in root.rglob("*_post_disaster.json") if p.parent.name=="labels"]
    if len(set(names)) != expected["matched_pairs"] or len(set(names)) != len(names):
        raise ValueError("Training tile IDs do not match the audited count")
    mapping = partition(names, seed)
    out.mkdir(exist_ok=True, parents=True)
    by_event = defaultdict(Counter)
    counts = {"fit": Counter(), "val": Counter()}
    areas = []
    skipped = 0
    previous = None
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with (stage/"tiles.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["tile","event","split"])
            for name, record in sorted(mapping.items()):
                writer.writerow([name, *record])
        with (stage/"fit.tsv").open("w", encoding="utf-8") as fit, (stage/"val.tsv").open("w", encoding="utf-8") as val:
            for pre,post,x,y,w,h,index in boxes(root.resolve()):
                if previous != post:
                    with Image.open(post) as img:
                        width,height = img.size
                    previous = post
                    event, split = mapping[post.stem.removesuffix("_post_disaster")]
                w = min(x+w,width)-max(x,0)
                h = min(y+h,height)-max(y,0)
                if min(w,h)<3:
                    skipped += 1
                    continue
                print(pre,post,max(0,x),max(0,y),w,h,index,sep="\t",file=fit if split=="fit" else val)
                counts[split][classes[index]] += 1
                by_event[event][classes[index]] += 1
                areas.append(w*h)
        combined = counts["fit"] + counts["val"]
        if any(combined[c] != expected[c] for c in classes) or skipped != expected["tiny_boxes"]:
            raise ValueError("Imported class or tiny-box counts differ from audit")
        if any(counts["fit"][c]<2 or counts["val"][c]<1 for c in classes):
            raise ValueError("Insufficient class support for training or validation")
        figures(stage, by_event, areas)
        report = dict(seed=seed, method="within-event tile holdout", regions=counts,
                      tiles=Counter(s for _,s in mapping.values()), usable=len(areas),
                      tiny_boxes=skipped, tile_manifest_sha256=hashlib.sha256((stage/"tiles.csv").read_bytes()).hexdigest())
        (stage/"split.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        for path in list(stage.iterdir()):
            path.replace(out/path.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit/summary.json"))
    parser.add_argument("--out", type=Path, default=Path("data/splits/dev2026"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.train, args.audit, args.out), indent=2))
