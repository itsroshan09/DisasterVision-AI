"""M8.3. CPU validation pilot for pre-event building proposals and XGBoost scoring."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import xgboost as xgb
from PIL import Image

from localization import aggregate, annotations, matches, write_csv
from roof_errors import read, resize

SEED = 2026
CUTS = (.05, .10, .15, .20, .25, .30, .40, .50, .60)


def partition(split):
    manifest = split/"tiles.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    cfg = json.loads((split/"split.json").read_text(encoding="utf8"))
    if digest != cfg["tile_manifest_sha256"]:
        raise ValueError("Manifest changed")
    groups, val, seen = defaultdict(list), {}, set()
    for r in read(manifest):
        name, event = r["tile"], r["event"]
        if name in seen or name.rsplit("_",1)[0] != event or r["split"] not in ("fit","val"):
            raise ValueError("Invalid partition: "+name)
        seen.add(name)
        if r["split"] == "fit":
            groups[event].append(name)
        else:
            val[name] = event
    if len(val) != cfg["tiles"]["val"] or len(seen)-len(val) != cfg["tiles"]["fit"]:
        raise ValueError("Tile count mismatch")
    def rank(name):
        return hashlib.sha256(f"roof:{SEED}:{name}".encode()).digest()
    fit = [name for event in sorted(groups) for name in sorted(groups[event],key=rank)[:(len(groups[event])+3)//4]]
    return fit, val, digest


def proposals(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h,w = gray.shape
    smooth = cv2.GaussianBlur(gray,(5,5),1)
    blocks = []
    for window, threshold in ((37,10),(85,19)):
        diff = smooth.astype(np.int16)-cv2.blur(smooth,(window,window))
        for sign in (1,-1):
            mask = (sign*diff > threshold).astype(np.uint8)
            mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
            _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
            x,y,bw,bh,area = stats[1:].T
            fill = area/(bw*bh)
            keep = (np.minimum(bw,bh)>=5)&(np.maximum(bw,bh)<=200)&(area>=45)&(fill>=.32)
            keep &= np.maximum(bw,bh) <= 4*np.minimum(bw,bh)
            idx = np.flatnonzero(keep)
            idx = idx[np.argsort(-(fill[idx]*np.sqrt(area[idx])),kind="stable")[:350]]
            boxes = np.column_stack((x,y,x+bw,y+bh))[idx]
            for s in (1.,1.25):
                b = np.rint(resize(boxes,s,w,h)).astype(int)
                blocks.append(np.column_stack((b,fill[idx],np.tile([sign,window,s],(len(b),1)))))
    raw = np.vstack(blocks)
    boxes = raw[:,:4].astype(int)
    bw,bh = (boxes[:,2:]-boxes[:,:2]).T
    features = [*raw[:,4:].T,bw,bh,bw/bh]
    outer = np.rint(resize(boxes,1.6,w,h)).astype(int)
    def means(ii, b):
        l,t,r,d = b.T
        return (ii[d,r]+ii[t,l]-ii[d,l]-ii[t,r])/((r-l)*(d-t))
    for channel in (*cv2.split(rgb),gray,cv2.Canny(smooth,40,100)):
        ii,sq = cv2.integral2(channel,sdepth=cv2.CV_64F,sqdepth=cv2.CV_64F)
        avg = means(ii,boxes)
        features.extend([avg, np.sqrt(np.maximum(0,means(sq,boxes)-avg**2)),avg-means(ii,outer)])
    return boxes, np.column_stack(features).astype(np.float32)


def positives(boxes, truth):
    result = np.zeros(len(boxes),dtype=bool)
    if not truth:
        return result
    b = np.asarray(truth)[None,:,:]
    for i in range(0,len(boxes),128):
        a = boxes[i:i+128,None,:]
        wh = np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])
        inter = np.maximum(0,wh).prod(axis=2)
        union = (a[:,:,2:]-a[:,:,:2]).prod(axis=2)+(b[:,:,2:]-b[:,:,:2]).prod(axis=2)-inter
        result[i:i+128] = (2*inter>=union).any(axis=1)
    return result


def tile(train, name):
    with Image.open(train/"images"/(name+"_pre_disaster.png")) as img:
        truth = annotations(train/"labels"/(name+"_pre_disaster.json"),*img.size)
        boxes, features = proposals(np.asarray(img.convert("RGB")))
    return truth, boxes, features


def suppress(boxes, scores):
    if not len(boxes):
        return np.array([],dtype=int)
    xywh = boxes.copy()
    xywh[:,2:] -= xywh[:,:2]
    return np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0., .35),dtype=int).ravel()[:1000]


def run(train,split,out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(2)
    fit,val,digest = partition(split)
    rng = np.random.default_rng(SEED)
    samples, labels = [], []
    for i,name in enumerate(fit,1):
        truth, boxes, f = tile(train,name)
        good = positives(boxes,truth)
        idx = rng.choice(len(f),min(600,len(f)),replace=False)
        samples.append(f[idx])
        labels.append(good[idx])
        if i%50==0:
            print("Fit tiles",i,"/",len(fit),flush=True)
    y = np.concatenate(labels)
    if not y.any() or y.all():
        raise ValueError("Both positive and negative proposals required")
    params = dict(objective="binary:logistic",max_depth=6,eta=.08,seed=SEED,
                  device="cpu",tree_method="hist",nthread=2)
    print("Training on",len(y),"proposals,",int(y.sum()),"positive",flush=True)
    model = xgb.train(params,xgb.DMatrix(np.vstack(samples),label=y.astype(int),nthread=2),num_boost_round=120)
    del samples
    rows = []
    for i,(name,event) in enumerate(val.items(),1):
        truth,boxes,f = tile(train,name)
        scores = model.inplace_predict(f) if len(f) else np.empty(0)
        idx = suppress(boxes,scores)
        for cut in CUTS:
            pred = boxes[idx[scores[idx]>=cut]].tolist()
            rows.append(dict(tile=name,event=event,cut=cut,buildings=len(truth),
                             candidates=len(pred),matched=matches(pred,truth)[1]))
        if i%50==0:
            print("Validation tiles",i,"/",len(val),flush=True)
    summary = [dict(cut=c,**aggregate([r for r in rows if r["cut"]==c])) for c in CUTS]
    best = max(summary,key=lambda r:(r["f1"],r["precision"],r["cut"]))
    selected = [r for r in rows if r["cut"]==best["cut"]]
    events = [dict(event=e,**aggregate([r for r in selected if r["event"]==e])) for e in sorted(set(val.values()))]
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"results"
        dest.mkdir()
        model.save_model(str(dest/"roof.ubj"))
        write_csv(dest/"summary.csv",summary)
        write_csv(dest/"events.csv",events)
        write_csv(dest/"tiles.csv",selected)
        cfg = dict(validation_only=True,manifest_sha256=digest,fit_tiles=fit,validation_tiles=len(val),
                   params=params,rounds=120,opencv=cv2.__version__,numpy=np.__version__,xgboost=xgb.__version__,
                   positive_iou=.5,nms_iou=.35,fit_cap_per_tile=600,score_cuts=CUTS,selected=best,
                   selection="Max pooled validation box F1 at IoU 0.50, then precision, then cut")
        (dest/"protocol.json").write_text(json.dumps(cfg,indent=2),encoding="utf8")
        dest.rename(out)
    print("Selected",best)
    return best


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,default=Path("data/raw/train"))
    p.add_argument("--split",type=Path,default=Path("data/splits/dev2026"))
    p.add_argument("--out",type=Path,default=Path("data/experiments/m8-run-003"))
    run(**vars(p.parse_args()))
