import numpy as np,pandas as pd
from cv5_eval import evaluate,params_from
from ms6_features import cue
from ms6_eval import summary as legacy_summary

def prepare(m,d,ix):
    rows=[]
    for r in m.itertuples(index=False):
        j=np.flatnonzero(d['V'][ix]==r.video)
        j=j[np.argsort(d['T'][ix[j]])];q=ix[j];t=d['T'][q]
        p=d['P'][q]
        cues=np.array([cue(d['X'][k],d['M'][k]) if k>=0 else 0. for k in p])
        # GT from RGB timeline, independent of whether pose is present.
        gt=d['T'][(d['V']==r.video)&(d['Y']==1)]
        rows.append((r,j,t,gt,cues))
    return rows

def report(r):
    e=legacy_summary(r);v=r[r.covered]
    tn=int(((v.label==0)&(v.pred==0)).sum());fp=int(((v.label==0)&(v.pred==1)).sum())
    fn=int(((v.label==1)&(v.pred==0)).sum());tp=int(((v.label==1)&(v.pred==1)).sum())
    div=lambda a,b:a/b if b else np.nan
    return dict(sequence_accuracy=div(tp+tn,len(v)),sequence_precision=div(tp,tp+fp),sequence_recall=div(tp,tp+fn),sequence_f1=div(2*tp,2*tp+fp+fn),fpr=div(fp,fp+tn),specificity=div(tn,tn+fp),coverage=e['coverage'],accuracy_all_lower_bound=e['accuracy_all_lower_bound'],tn=tn,fp=fp,fn=fn,tp=tp,event_precision=e['precision'],event_recall=e['recall'],event_f1=e['f1'],event_fp=e['fp'])

def select(rows,p):
    trials=[]
    for threshold in np.arange(.15,.91,.05):
        for confirm in (.1,.2,.4,.6):
            for tau in (0.,.15):
                params=dict(threshold=float(threshold),confirm_s=confirm,tau=tau,bonus=0.)
                r=evaluate(rows,p,params);d=report(r)
                utility=.55*d['accuracy_all_lower_bound']+.25*d['sequence_f1']+.20*d['event_recall']
                trials.append(dict(**params,**d,utility=utility))
    tab=pd.DataFrame(trials)
    return choose(tab),tab

def choose(tab):
    e=tab[(tab.sequence_recall>=.85)&(tab.fpr<=.15)]
    if e.empty:e=tab[tab.sequence_recall>=.80]
    if e.empty:e=tab
    return e.sort_values(['utility','sequence_recall','fpr'],ascending=[False,False,True]).iloc[0].to_dict()

def delays(res,rows):
    gt={r.video:pos for r,_,_,pos,_ in rows}
    records=[]
    for r in res.itertuples():
        pos=gt[r.video]
        if r.label and len(pos):
            records.append(dict(video=r.video,annotation_start=pos[0],first_alarm=r.first_alarm,delay_s=r.first_alarm-pos[0] if np.isfinite(r.first_alarm) else np.nan,matched=r.matched))
    return pd.DataFrame(records,columns=['video','annotation_start','first_alarm','delay_s','matched'])
