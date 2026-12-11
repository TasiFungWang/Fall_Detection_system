import numpy as np,pandas as pd
from cv5_eval import evaluate,metrics,PARAM_KEYS,params_from
from ms6_features import cue
def prepare(m,V,T,Y,X,M):
    group={}
    for i,v in enumerate(V):group.setdefault(str(v),[]).append(i)
    cues=np.array([cue(x,mask) for x,mask in zip(X,M)])
    rows=[]
    for r in m.itertuples(index=False):
        ix=np.array(group.get(r.video,[]),dtype=int);ix=ix[np.argsort(T[ix])]
        rows.append((r,ix,T[ix],T[ix][Y[ix]==1],cues[ix]))
    return rows
def summary(r):
    d=metrics(r);v=r[r.covered]
    correct=int((v.label==v.pred).sum())
    d['sequence_accuracy']=correct/len(v) if len(v) else np.nan
    d['accuracy_all_lower_bound']=correct/len(r) if len(r) else np.nan
    d['sequence_precision']=float((v.label[v.pred==1]==1).mean()) if (v.pred==1).any() else np.nan
    d['sequence_recall_covered']=float(v[v.label==1].pred.mean()) if (v.label==1).any() else np.nan
    return d
def calibrate(rows,p):
    trials=[]
    for q in np.arange(.25,.86,.05):
        for c in (.2,.4,.6):
            for tau in (0.,.15):
                for bonus in (0.,.05):
                    params=dict(threshold=float(q),confirm_s=c,tau=tau,bonus=bonus)
                    r=evaluate(rows,p,params);d=summary(r)
                    # accuracy 不能用漏報或無覆蓋掩飾；優先驗證 Recall/FPR 條件。
                    utility=.4*d['accuracy_all_lower_bound']+.4*d['f1']+.2*d['recall']
                    trials.append(dict(**params,**d,utility=utility))
    tab=pd.DataFrame(trials)
    e=tab[(tab.recall>=.85)&(tab.fpr<=.15)]
    if e.empty:e=tab[tab.recall>=.8]
    if e.empty:e=tab
    best=e.sort_values(['utility','recall','fpr'],ascending=[False,False,True]).iloc[0].to_dict()
    return best,tab
