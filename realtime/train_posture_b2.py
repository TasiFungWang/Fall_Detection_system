"""B2 six-class posture: person-disjoint development evaluation."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from posture_features import VERSION
LABELS=("standing","walking","sitting","bending","squatting","lying")
def label(s):
    return "lying" if s in ("supine_lying","side_lying","prone_lying") else s
def weights(y,c,balance):
    _,inv,n=np.unique(c,return_inverse=True,return_counts=True)
    w=1/n[inv].astype(float)
    if balance:
        for k in np.unique(y):
            m=y==k;w[m]/=w[m].sum()
    return w/w.mean()
def build(name):
    kw=dict(n_estimators=250,min_samples_leaf=3,random_state=42,n_jobs=2)
    if name=="ET_base":return ExtraTreesClassifier(**kw,class_weight="balanced")
    if name=="ET_bal":return ExtraTreesClassifier(**kw)
    if name=="RF_bal":return RandomForestClassifier(**kw)
    if name=="SVM":return make_pipeline(StandardScaler(),SVC(C=3,probability=True,random_state=42))
    return ExtraTreesClassifier(n_estimators=250,min_samples_leaf=1,max_features=.7,random_state=42,n_jobs=2)
def fit(name,X,y,c):
    m=build(name);w=weights(y,c,name!="ET_base")
    if name=="SVM":m.fit(X,y,svc__sample_weight=w)
    else:m.fit(X,y,sample_weight=w)
    return m
def main():
    base=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser()
    ap.add_argument("--features",type=Path,default=base/"posture_b_outputs/posture_features.npz")
    ap.add_argument("--audit",type=Path,default=base/"posture_b_outputs/extraction_audit.json")
    ap.add_argument("--out",type=Path,default=base/"posture_b2_outputs")
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d=np.load(a.features,allow_pickle=False)
    if str(d["version"])!=VERSION:raise ValueError("Feature version mismatch")
    X,y,p,c=(d[k] for k in ("X","y","person","clip"))
    keep=y!="kneeling"; X,y,p,c=X[keep],np.array([label(s) for s in y[keep]]),p[keep],c[keep]
    if X.ndim!=2 or X.shape[1]!=190 or not np.isfinite(X).all():raise ValueError("Invalid features")
    people=np.unique(p)
    if len(people)<2:raise ValueError("Need two or more people")
    audit=json.loads(a.audit.read_text(encoding="utf-8-sig"))
    norm=lambda s:s.replace(chr(92),"/")
    c=np.array([norm(s) for s in c])
    expected={norm(r["clip"]):(r["person"],label(r["label"])) for r in audit if label(r["label"]) in LABELS}
    if not set(c)<=set(expected):raise ValueError("Audit and features mismatch")
    names=("ET_base","ET_bal","RF_bal","SVM","ET_tuned")
    records=[]; metrics={}
    for name in names:
        rows=[]
        for person in people:
            tr=p!=person;te=~tr
            if set(y[tr])!=set(LABELS):raise ValueError("Missing training classes")
            m=fit(name,X[tr],y[tr],c[tr])
            prob=m.predict_proba(X[te]);ct=c[te]
            for clip,(owner,truth) in expected.items():
                if owner!=person:continue
                mask=ct==clip
                if not mask.any():pred="UNKNOWN";conf=0.
                else:
                    avg=prob[mask].mean(0);pred=str(m.classes_[avg.argmax()]);conf=float(avg.max())
                rows.append(dict(model=name,person=str(person),clip=clip,true=truth,pred=pred,confidence=conf,windows=int(mask.sum())))
        yt=[r["true"] for r in rows];yp=[r["pred"] for r in rows]
        valid=[r for r in rows if r["windows"]]
        folds={}
        for person in people:
            rr=[r for r in rows if r["person"]==person]
            folds[str(person)]={"accuracy":accuracy_score([r["true"] for r in rr],[r["pred"] for r in rr]),"macro_f1":f1_score([r["true"] for r in rr],[r["pred"] for r in rr],labels=LABELS,average="macro",zero_division=0),"n":len(rr)}
        metrics[name]=dict(accuracy=accuracy_score(yt,yp),valid_accuracy=accuracy_score([r["true"] for r in valid],[r["pred"] for r in valid]),macro_f1=f1_score(yt,yp,labels=LABELS,average="macro",zero_division=0),coverage=len(valid)/len(rows),folds=folds,report=classification_report(yt,yp,labels=LABELS,output_dict=True,zero_division=0),confusion=confusion_matrix(yt,yp,labels=[*LABELS,"UNKNOWN"]).tolist())
        records.extend(rows);print(name,metrics[name]["accuracy"],metrics[name]["macro_f1"],flush=True)
    best=max(names,key=lambda n:metrics[n]["macro_f1"])
    # Rejection is a separate development diagnostic; not used to select the model.
    reject=[]
    for threshold in (.0,.45,.55,.65):
        rr=[r for r in records if r["model"]==best]
        yt=[r["true"] for r in rr];yp=[r["pred"] if r["confidence"]>=threshold else "UNKNOWN" for r in rr]
        covered=[i for i,v in enumerate(yp) if v!="UNKNOWN"]
        reject.append(dict(threshold=threshold,coverage=len(covered)/len(rr),accuracy_all=accuracy_score(yt,yp),accuracy_covered=accuracy_score([yt[i] for i in covered],[yp[i] for i in covered]) if covered else None))
    model=fit(best,X,y,c)
    joblib.dump(dict(model=model,version=VERSION,labels=LABELS,model_name=best,threshold=.45),a.out/"posture_b2.joblib",compress=3)
    result=dict(labels=LABELS,selected=best,metrics=metrics,rejection=reject,development_only=True,feature_count=len(X),expected_clips=len(expected))
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (a.out/"clip_predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    print("Selected",best)
if __name__=="__main__":main()
