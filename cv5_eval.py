"""同時報告 sequence-any 與 v0.4 時間配對 proxy，缺失資料不當正常。"""
import numpy as np
import pandas as pd
from cv5_alarm import alarm_times,motion_cue
def prepare(m,V,T,Y,X):
    # 每一條序列的索引只計算一次，加速門檻搜尋。
    grouped={}
    for i,v in enumerate(V):grouped.setdefault(str(v),[]).append(i)
    cues=np.array([motion_cue(w) for w in X])
    rows=[]
    for r in m.itertuples(index=False):
        ix=np.array(grouped.get(r.video,[]),dtype=int);ix=ix[np.argsort(T[ix])]
        rows.append((r,ix,T[ix],T[ix][Y[ix]==1],cues[ix]))
    return rows
def evaluate(rows,p,params,policy=None):
    out=[]
    for r,ix,t,pos,cue in rows:
        a=alarm_times(t,p[ix],cue,params) if policy is None else policy(t,p[ix])
        matched=bool(len(pos) and any(v>=pos[0] and v<=pos[-1]+.5 and np.min(np.abs(pos-v))<=.5 for v in a))
        out.append(dict(video=r.video,dataset=r.dataset,label=r.is_fall,covered=bool(len(ix)),pred=int(bool(a)),alarms=len(a),matched=int(matched),first_alarm=a[0] if a else np.nan))
    return pd.DataFrame(out)
def metrics(r):
    pos=r.label==1;neg=~pos
    tp=int((pos & (r.matched==1)).sum());fp=int(r.alarms.sum())-tp;fn=int(pos.sum())-tp
    pr=tp/(tp+fp) if tp+fp else 0.
    rec=tp/(tp+fn) if tp+fn else np.nan
    n=r[neg&r.covered];fpr=float(n.pred.mean()) if len(n) else np.nan
    return dict(precision=pr,recall=rec,f1=2*pr*rec/(pr+rec) if pr+rec>0 else 0.,fpr=fpr,coverage=float(r.covered.mean()),tp=tp,fp=fp,fn=fn,negative_covered=len(n),sequence_recall=float(r[pos].pred.mean()) if pos.any() else np.nan)
def calibrate(rows,p):
    trials=[]
    # 固定候選，不在 test 調參。
    for q in np.arange(.25,.86,.05):
        for c in (.2,.4,.6):
            for tau in (0.,.15):
                for bonus in (0.,.05):
                    params=dict(threshold=float(q),confirm_s=c,tau=tau,bonus=bonus)
                    r=evaluate(rows,p,params);m=metrics(r)
                    ds=[metrics(part) for _,part in r.groupby('dataset')]
                    macro_recall=float(np.nanmean([x['recall'] for x in ds]))
                    macro_fpr=float(np.nanmean([x['fpr'] for x in ds]))
                    # 重視資料集間平衡、漏報成本及誤報。
                    utility=.45*macro_recall+.35*m['f1']+.2*(1-macro_fpr)
                    trials.append(dict(**params,**m,macro_recall=macro_recall,macro_fpr=macro_fpr,utility=utility))
    table=pd.DataFrame(trials)
    eligible=table[(table.recall>=.8)&(table.fpr<=.25)]
    if eligible.empty:eligible=table[table.recall>=.8]
    if eligible.empty:eligible=table
    best=eligible.sort_values(['utility','recall','fpr'],ascending=[False,False,True]).iloc[0].to_dict()
    return best,table
PARAM_KEYS=('threshold','confirm_s','tau','bonus')
def params_from(row):return {k:float(row[k]) for k in PARAM_KEYS}
