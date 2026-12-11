"""Realtime v0.3 phase 1: replay saved v0.2 A scores (no YOLO or training).
Requires numpy and pandas. All results are development-only.
"""
import argparse, itertools, json, zipfile, math
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

def replay(df, cfg):
    """Replicate A alarm; optional bounded motion adjustment, dual confirmation.
    Never uses class, person, cue or future samples to make alarm decisions.
    """
    threshold, tau, confirm, fast_threshold, fast_confirm, motion = cfg
    last=ema=high=fast=low=None
    state="NORMAL"; previous_id=None
    events=[]; trace=[]
    for r in df.itertuples(index=False):
        t=float(r.time_sec); p=r.score
        tid=None if pd.isna(r.track_id) else r.track_id
        ready=bool(r.ready) and pd.notna(p) and math.isfinite(p)
        dt=t-last if last is not None else 0.
        if not ready or tid!=previous_id or last is None or dt<=0 or dt>.25:
            last=ema=high=fast=low=None
            state="NORMAL"; dt=0.
        previous_id=tid
        if not ready:
            trace.append(("UNKNOWN",False,np.nan)); continue
        last=t
        alpha=math.exp(-dt/tau) if ema is not None and tau>0 else 0.
        ema=p if ema is None else alpha*ema+(1-alpha)*p
        adjust=0.
        if motion and pd.notna(r.hip_velocity) and pd.notna(r.angle_change):
            if r.hip_velocity<-.12 and r.angle_change<-12:
                adjust=-motion
            elif .05<r.hip_velocity<.35 and abs(r.angle_change)<15:
                adjust=-motion*.5
        score=max(0.,min(1.,ema+adjust))
        event=False
        if score>=threshold:
            high=t if high is None else high
            low=None
            if fast_threshold is not None and score>=fast_threshold:
                fast=t if fast is None else fast
            else: fast=None
            if state!="FALL":
                state="SUSPECTED"
                if t-high>=confirm-1e-8 or (fast is not None and t-fast>=fast_confirm-1e-8):
                    state="FALL"; event=True;events.append(t)
        else:
            high=fast=None
            if state=="FALL":
                if score<max(0,threshold-.1):
                    low=t if low is None else low
                    if t-low>=1.:state="NORMAL"
                else:low=None
            else:state="NORMAL"
        trace.append((state,event,score))
    return events, trace

def load_inputs(clip_csv, samples_zip):
    clips=pd.read_csv(clip_csv)
    clips=clips[clips.variant=="A"].copy()
    if clips.empty or clips["clip"].duplicated().any():raise ValueError("Missing or duplicate A clips")
    data=[]
    with zipfile.ZipFile(samples_zip) as z:
        names=set(z.namelist())
        for r in clips.to_dict("records"):
            name=str(r["sample_file"]).replace("\\","/")
            if name not in names:raise ValueError("Missing "+name)
            df=pd.read_csv(z.open(name))
            if len(df)!=int(r["samples"]) or not df.time_sec.is_monotonic_increasing or df.time_sec.duplicated().any():
                raise ValueError("Invalid sample timestamps/count: "+name)
            data.append((r,df))
    return data

def run(data,cfg):
    rows=[]
    for r,df in data:
        ev,trace=replay(df,cfg)
        ready=bool(df.ready.any())
        # Cue is 5s in recording protocol, NOT annotated onset.
        rows.append(dict(clip=r["clip"],person=r["person"],view=r["view"],label=r["label"],
            ground_truth=int(r["ground_truth"]),excluded=int(r["excluded"]),
            prediction=int(bool(ev)) if ready else None,
            pre_cue=int(any(t<5 for t in ev)),post_cue=int(any(t>=5 for t in ev)),
            alarm_times=";".join(f"{t:.6f}" for t in ev),
            ready_coverage=float(df.ready.mean())))
    return pd.DataFrame(rows)

def summarize(rows):
    y=rows.ground_truth; q=rows.prediction
    tp=int(((y==1)&(q==1)).sum());tn=int(((y==0)&(q==0)).sum())
    fp=int(((y==0)&(q==1)).sum());fn=int(((y==1)&(q==0)).sum())
    up=int(((y==1)&q.isna()).sum());un=int(((y==0)&q.isna()).sum())
    ratio=lambda a,b:a/b if b else float("nan")
    return dict(n=len(rows),TP=tp,TN=tn,FP=fp,FN=fn,unknown_positive=up,unknown_negative=un,
        accuracy=ratio(tp+tn,len(rows)),recall=ratio(tp,tp+fn+up),precision=ratio(tp,tp+fp),
        f1=ratio(2*tp,2*tp+fp+fn+up),fpr=ratio(fp,fp+tn),
        ready_coverage=rows.ready_coverage.mean(),
        pre_cue_positive=int(((y==1)&(rows.pre_cue==1)).sum()),
        post_cue_positive=int(((y==1)&(rows.post_cue==1)).sum()),
        lie_down_fp=int(((rows.label=="lie_down")&(q==1)).sum()),
        recovery_fp=int(((rows.label=="recovery")&(q==1)).sum()))

BASE=(.3,.15,.2,None,0.,0.)
def configs():
    yield BASE
    for th,tau,cf in itertools.product([.25,.3,.35],[0.,.1,.15,.25],[.1,.2,.3,.45]):
        if (th,tau,cf,None,0.,0.)!=BASE:yield (th,tau,cf,None,0.,0.)
    for th,cf,ft,mo in itertools.product([.25,.3,.35],[.2,.45],[.55,.65],[0.,.12,.24]):
        yield (th,.15,cf,ft,.1,mo)
    for mo in [.12,.24,.36]:
        yield (.3,.15,.2,None,0.,mo)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--clips",type=Path,default=Path("clip_results(1).csv"))
    ap.add_argument("--samples",type=Path,default=Path("samples(1).zip"))
    ap.add_argument("--out",type=Path,default=None)
    args=ap.parse_args()
    out=args.out or Path("webcam_replay_v03_outputs")/datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True,exist_ok=True)
    data=load_inputs(args.clips,args.samples)
    base=run(data,BASE)
    expected=pd.Series([r["prediction"] for r,_ in data])
    same=(base.prediction.eq(expected)|(base.prediction.isna()&expected.isna()))
    if not same.all():raise RuntimeError("A replay mismatch; investigate before searching")
    base.to_csv(out/"A_replay.csv",index=False,encoding="utf-8-sig")
    configs_list=list(configs()); metrics=[]; results={}
    for i,cfg in enumerate(configs_list):
        rows=run(data,cfg);results[i]=rows
        primary=rows[rows.excluded==0]
        for group,sub in [("all",primary),("P01",primary[primary.person=="P01"]),("P02",primary[primary.person=="P02"]),("including_slow",rows)]:
            metrics.append(dict(config_id=i,group=group,threshold=cfg[0],tau=cfg[1],confirm=cfg[2],fast_threshold=cfg[3],fast_confirm=cfg[4],motion_penalty=cfg[5],**summarize(sub)))
        print(f"{i+1}/{len(configs_list)}",flush=True)
    m=pd.DataFrame(metrics);m.to_csv(out/"grid_metrics.csv",index=False,encoding="utf-8-sig")
    # Select using P01 only; enforce no loss of cue-after hits or video recall vs A.
    # P02 is an already inspected development comparison, not a fresh test.
    train=m[m.group=="P01"].copy();baseline=train[train.config_id==0].iloc[0]
    eligible=train[(train.recall>=baseline.recall)&(train.post_cue_positive>=baseline.post_cue_positive)&(train.unknown_positive<=baseline.unknown_positive)]
    selected=int(eligible.sort_values(["f1","pre_cue_positive","lie_down_fp","recovery_fp","config_id"],ascending=[False,True,True,True,True]).iloc[0].config_id)
    compare=m[m.config_id.isin([0,selected])]
    compare.to_csv(out/"selected_metrics.csv",index=False,encoding="utf-8-sig")
    results[selected].to_csv(out/"selected_clips.csv",index=False,encoding="utf-8-sig")
    (out/"selected_config.json").write_text(json.dumps(dict(config_id=selected,config=dict(zip(["threshold","tau","confirm","fast_threshold","fast_confirm","motion_penalty"],configs_list[selected])),development_only=True,selection_group="P01",cue_seconds=5,tracking_changed=False),indent=2))
    print(compare.to_string(index=False))
    print("Saved",out)

if __name__=="__main__":main()
