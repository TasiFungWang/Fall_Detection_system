"""Extract from raw recordings and evaluate person-disjoint RF / ExtraTrees."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from posture_features import LABELS,VERSION,Window,select

def extract(root,out,weights):
    import cv2,torch
    from ultralytics import YOLO
    X=[];Y=[];P=[];C=[];V=[]; audit=[]
    device=0 if torch.cuda.is_available() else "cpu"
    for path in sorted(root.rglob("metadata.json")):
        m=json.loads(path.read_text(encoding="utf-8-sig"))
        label=m.get("label"); person=m.get("person")
        if m.get("mode") not in ("pose","activity") or label not in LABELS or not m.get("complete") or not person: continue
        clip=str(path.parent.relative_to(root)); raw=path.parent/"raw.mp4"
        try:
            with (path.parent/"frames.csv").open(encoding="utf-8-sig") as f:
                ts=np.array([float(r["capture_time_sec"]) for r in csv.DictReader(f)])
            if len(ts)<2 or not np.isfinite(ts).all() or np.any(np.diff(ts)<=0): raise ValueError("invalid timestamps")
            cap=cv2.VideoCapture(str(raw))
            model=YOLO(str(weights)); win=Window(); active=None; missing=None; next_t=0.; n=0; accepted=0; seen=0
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if n>=len(ts): raise ValueError("more frames than timestamps")
                    t=ts[n]-ts[0]; n+=1
                    if t<next_t: continue
                    next_t=t+.1-1e-6
                    r=model.track(frame,persist=True,tracker="bytetrack.yaml",conf=.35,imgsz=640,device=device,verbose=False)[0]
                    target=select(r,active)
                    if target is None:
                        if missing is None: missing=t
                        if t-missing>.5: active=None
                        win.reset(); continue
                    active,b,k=target; missing=None
                    f=win.step(t,k,b,active)
                    if t<1.2 or t>ts[-1]-ts[0]-.5: continue
                    seen+=1
                    if f is not None:
                        X.append(f);Y.append(label);P.append(person);C.append(clip);V.append(m.get("view","unknown"));accepted+=1
                if n!=len(ts): raise ValueError("video/timestamp count mismatch")
                audit.append(dict(clip=clip,label=label,person=person,accepted=accepted,eligible=seen,status="ok"))
            finally: cap.release()
        except Exception as e:
            keep=[i for i,c in enumerate(C) if c!=clip]
            X,Y,P,C,V=([a[i] for i in keep] for a in (X,Y,P,C,V))
            audit.append(dict(clip=clip,label=label,person=person,accepted=0,eligible=0,status=str(e)))
        print(clip,audit[-1],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/"extraction_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    if not X: raise RuntimeError("No usable clips; inspect extraction_audit.json")
    np.savez_compressed(out/"posture_features.npz",X=np.asarray(X),y=Y,person=P,clip=C,view=V,version=VERSION)

def train(out):
    import joblib
    from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
    from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
    d=np.load(out/"posture_features.npz"); X,y,p,c=(d[k] for k in ("X","y","person","clip"))
    if str(d["version"])!=VERSION: raise ValueError("feature version mismatch")
    people=np.unique(p)
    if len(people)<2: raise ValueError("Need at least two people")
    def build(name):
        cls=RandomForestClassifier if name=="RF" else ExtraTreesClassifier
        return cls(n_estimators=250,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1)
    def weights(clips):
        _,inv,count=np.unique(clips,return_inverse=True,return_counts=True)
        return 1/count[inv]*len(clips)/len(count)
    metrics=[]; records=[]
    for name in ("RF","ET"):
        for person in people:
            tr=p!=person; te=~tr
            if set(y[tr])!=set(LABELS): raise ValueError(f"Missing training classes for held-out {person}: {set(LABELS)-set(y[tr])}")
            model=build(name);model.fit(X[tr],y[tr],sample_weight=weights(c[tr]))
            prob=model.predict_proba(X[te]); yt=y[te]; ct=c[te]
            true=[]; pred=[]
            for clip in np.unique(ct):
                mask=ct==clip; avg=prob[mask].mean(0); label=model.classes_[avg.argmax()]
                true.append(yt[mask][0]);pred.append(label)
                records.append(dict(model=name,person=person,clip=clip,true=true[-1],pred=label,confidence=float(avg.max())))
            metrics.append(dict(model=name,person=person,n=len(true),accuracy=accuracy_score(true,pred),macro_f1=f1_score(true,pred,labels=LABELS,average="macro",zero_division=0),report=classification_report(true,pred,labels=LABELS,zero_division=0,output_dict=True),confusion=confusion_matrix(true,pred,labels=LABELS).tolist()))
    scores={name:np.mean([r["macro_f1"] for r in metrics if r["model"]==name]) for name in ("RF","ET")}
    best=max(scores,key=scores.get); model=build(best);model.fit(X,y,sample_weight=weights(c))
    joblib.dump(dict(model=model,version=VERSION,labels=LABELS),out/"posture_b1.joblib")
    (out/"metrics.json").write_text(json.dumps(dict(labels=LABELS,folds=metrics,selection=scores,selected=best,development_only=True),indent=2),encoding="utf-8")
    with (out/"clip_predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    print("Development macro F1:",scores,"Selected:",best)
if __name__=="__main__":
    ap=argparse.ArgumentParser(); base=Path(__file__).resolve().parent
    ap.add_argument("--recordings",type=Path,default=base/"recordings")
    ap.add_argument("--out",type=Path,default=base/"posture_b_outputs")
    ap.add_argument("--weights",default=str(base.parent/"yolo11n-pose.pt"))
    ap.add_argument("--reuse",action="store_true");a=ap.parse_args()
    if not a.reuse: extract(a.recordings,a.out,a.weights)
    train(a.out)
