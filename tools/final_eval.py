"""One-command xBD test evaluation. No selection or fitting on test observations."""
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import xgboost as xgb
from PIL import Image
from sklearn.utils.class_weight import compute_sample_weight

from compare_models import load, write_csv
from event_holdout import metrics, predict
from learned_roofs import aggregate, matches, read, suppress, tile
from xbd import boxes, classes
from xgb_ablation import TARGETS, DROP

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(path):
    model = xgb.Booster()
    model.load_model(str(path))
    model.set_param({"nthread":2})
    return model


def prepare(root, work, names, expected):
    previous = None
    ids, labels = [], []
    with (work/"test.tsv").open("w", encoding="utf8") as f:
        for pre, post, x, y, w, h, label in boxes(root):
            if post != previous:
                with Image.open(post) as image:
                    width, height = image.size
                previous = post
                name = post.stem.removesuffix("_post_disaster")
                if name not in names:
                    raise ValueError("Unknown test tile")
            w, h = min(x+w,width)-max(x,0), min(y+h,height)-max(y,0)
            if min(w,h) < 3:
                continue
            print(pre,post,max(x,0),max(y,0),w,h,label,sep="\t",file=f)
            ids.append(name)
            labels.append(label)
    if np.bincount(labels,minlength=4).tolist() != expected:
        raise ValueError("Test class counts differ from audited partition")
    return np.array(ids), np.array(labels)


def run(data):
    exp = data/"experiments"
    out = exp/"m10-run-001"
    if out.exists():
        raise FileExistsError(f"Existing results preserved: {out}")
    test, split = data/"raw/test", data/"splits/dev2026"
    m6, m8 = exp/"m6-run-002", exp/"m8-run-003"
    cfg = json.loads((m6/"protocol.json").read_text())
    roof = json.loads((m8/"protocol.json").read_text())
    audit = json.loads((data/"audit/summary.json").read_text())
    manifest = split/"tiles.csv"
    if (audit["errors"] or not cfg["validation_only"] or not roof["validation_only"]
            or digest(manifest)!=cfg["inputs"]["tiles.csv"] or digest(manifest)!=roof["manifest_sha256"]
            or cfg["xgboost"]!=xgb.__version__ or roof["xgboost"]!=xgb.__version__ or roof["opencv"]!=cv2.__version__):
        raise ValueError("Audit, version or training manifest mismatch")
    names = sorted(p.name.removesuffix("_pre_disaster.png") for p in (test/"images").glob("*_pre_disaster.png"))
    info = audit["splits"]["test"]
    if len(names)!=info["matched_pairs"] or set(names).intersection(r["tile"] for r in read(manifest)):
        raise ValueError("Test tile count mismatch or training overlap")
    cv2.setNumThreads(2)
    print("Checking frozen models and reproducing five-feature controls...",flush=True)
    fit,y = load(exp/"m6-features","fit",cfg["inputs"])
    val,vy = load(exp/"m6-features","val",cfg["inputs"])
    keep = [i for i in range(10) if i not in DROP["all_five_added"]]
    controls = read(exp/"m6-run-003"/"retuned.csv")
    models, thresholds, hashes = {}, {}, {}
    detector = checkpoint(m8/"roof.ubj")
    hashes["roof.ubj"] = digest(m8/"roof.ubj")
    cut = roof["selected"]["cut"]
    dtrain = xgb.DMatrix(fit[:,keep],label=y,weight=compute_sample_weight("balanced",y),nthread=2)
    for name,policy in TARGETS.items():
        settings = cfg["grid"][name]
        hashes[name] = digest(m6/(name+".ubj"))
        full = checkpoint(m6/(name+".ubj"))
        reduced = xgb.train(settings["params"],dtrain,num_boost_round=settings["rounds"])
        for removed,model,cols in [("none",full,list(range(10))),("all_five_added",reduced,keep)]:
            ref = next(r for r in controls if r["model"]==name and r["removed"]==removed and r["policy"]==policy)
            t = float(ref["threshold"])
            p = model.predict(xgb.DMatrix(val[:,cols],nthread=2)).astype(float)
            if removed=="none" and not np.array_equal(p,np.load(m6/(name+".npy"),allow_pickle=False)):
                raise ValueError("Changed checkpoint: "+name)
            for k,v in metrics(vy,predict(p,t)).items():
                if k in ref and abs(float(ref[k])-v)>1e-10:
                    raise ValueError("Validation control failed: "+name+" "+k)
            key = name+("_full" if removed=="none" else "_retained5")
            models[key], thresholds[key] = (model,cols),t
    with TemporaryDirectory(dir=exp) as tmp:
        work = Path(tmp).resolve()
        dest = work/"results"
        dest.mkdir()
        sources = [str(p) for folder in ("src","research") for p in (ROOT/folder).glob("*.java")]
        subprocess.run(["java","-m","jdk.compiler/com.sun.tools.javac.Main","-encoding","UTF-8","-d",str(work),*sources],check=True)
        java = ["java","-Xmx2g","-cp",str(work)]
        ids, actual = prepare(test.resolve(),work,set(names),[info[c] for c in classes])
        subprocess.run(java+["TestFeatures",str(work/"test.tsv"),str(work/"features.tsv")],check=True)
        a = np.loadtxt(work/"features.tsv",delimiter="\t",ndmin=2)
        if not np.array_equal(actual,a[:,0]):
            raise ValueError("Feature order mismatch")
        predictions = {"always_no_damage":np.zeros_like(actual)}
        for key,(model,cols) in models.items():
            p = model.predict(xgb.DMatrix(a[:,1:][:,cols],nthread=2)).astype(float)
            predictions[key] = predict(p,thresholds[key])
        np.savez_compressed(dest/"predictions.npz",tile=ids,actual=actual,**predictions)
        events = np.array([s.rsplit("_",1)[0] for s in ids])
        summary, detail, confusion = [], [], []
        for key,pred in predictions.items():
            summary.append(dict(model=key,**metrics(actual,pred)))
            matrix = np.bincount(4*actual+pred,minlength=16).reshape(4,4)
            for label,row in zip(classes,matrix):
                confusion.append(dict(model=key,actual=label,**dict(zip(classes,row))))
            for event in np.unique(events):
                mask = events==event
                detail.append(dict(model=key,event=event,**metrics(actual[mask],pred[mask])))
        (work/"names.txt").write_text("\n".join(names))
        with (work/"java.tsv").open("wb") as stream:
            subprocess.run(java+["RoofCandidates",str(test/"images"),str(work/"names.txt")],stdout=stream,check=True)
        rows = []
        with (work/"java.tsv").open() as stream:
            for i,(name,line) in enumerate(zip(names,stream,strict=True),1):
                key,_,_,*fields = line.strip().split("\t")
                if name!=key:
                    raise ValueError("Detector tile mismatch")
                baseline = [list(map(int,b.split(","))) for b in fields]
                truth,b,f = tile(test,name)
                scores = detector.inplace_predict(f) if len(f) else np.empty(0)
                idx = suppress(b,scores)
                learned = b[idx[scores[idx]>=cut]].tolist()
                for method,proposals in [("java",baseline),("learned",learned)]:
                    rows.append(dict(tile=name,method=method,buildings=len(truth),
                                     candidates=len(proposals),matched=matches(proposals,truth)[1]))
                if i%100==0:
                    print("Scoring roofs",i,"/",len(names),flush=True)
        loc = [dict(method=k,**aggregate([r for r in rows if r["method"]==k])) for k in ("java","learned")]
        for stem,content in [("classification",summary),("events",detail),("confusion",confusion),
                             ("localization",loc),("tiles",rows)]:
            write_csv(dest/(stem+".csv"),content)
        protocol = dict(thresholds=thresholds,roof_cut=cut,iou=.5,checkpoints=hashes,
                        test_manifest=digest(work/"test.tsv"),test_tiles=len(names),regions=len(actual),
                        xgboost=xgb.__version__,opencv=cv2.__version__,training_inputs=cfg["inputs"],
                        scope="Known-box classification and separate pre-event box detection. Shared events.")
        (dest/"protocol.json").write_text(json.dumps(protocol,indent=2))
        dest.rename(out)
    print("Saved",out)
    for r in summary:
        print(r["model"],"Macro-F1 %.4f  damage recall %.4f"%(r["macro_f1"],r["damage_recall"]))
    for r in loc:
        print(r["method"],"localization F1 %.4f  recall %.4f"%(r["f1"],r["recall"]))


if __name__=="__main__":
    run(ROOT/"data")
