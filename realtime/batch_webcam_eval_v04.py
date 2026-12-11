"""Offline evaluation of the original v0.9 D realtime pipeline. No training.
Place next to realtime_joint9.py. Uses recorder timestamps, not MP4 playback time.
"""
import argparse, csv, json, math
from pathlib import Path
from datetime import datetime
from collections import Counter
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from realtime_joint9 import ROOT, Session, JointNet, VERSION
from alarm_v2 import ImprovedSession
from system_v04 import Scheduler, TargetSelector

HERE = Path(__file__).resolve().parent

def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def avg(values):
    return round(float(np.mean(values)), 4) if values else ''


VARIANTS=('legacy','grid','adaptive')

def evaluate(folder,meta,net,params,device,weights,out,variants,roi):
    # Separate trackers are necessary because different schedules see different frames.
    return [r for v in variants for r in evaluate_one(folder,meta,net,params,device,weights,out,[v],roi)]

def evaluate_one(folder,meta,net,params,device,weights,out,variants,roi):
    timestamps=read_rows(folder/'frames.csv')
    ts=[float(r['capture_time_sec']) for r in timestamps]
    if not ts or any(not math.isfinite(t) for t in ts) or any(b<=a for a,b in zip(ts,ts[1:])):
        raise ValueError('Invalid timestamps')
    if any(int(r['frame'])!=i for i,r in enumerate(timestamps)):
        raise ValueError('Invalid frame indices')
    pose=YOLO(weights)
    sessions={v:ImprovedSession(net,params,device,'A') for v in variants}
    for s in sessions.values():
        s.alarm.threshold=.30
        s.alarm.confirm=.30
    variant=variants[0]
    scheduler=Scheduler(10,'legacy' if variant=='legacy' else 'grid')
    selector=TargetSelector(roi) if variant=='adaptive' else None
    rows={v:[] for v in variants}
    cap=cv2.VideoCapture(str(folder/'raw.mp4'))
    if not cap.isOpened():
        cap.release();raise RuntimeError('Cannot open raw.mp4')
    n=0; next_t=0.
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if n>=len(ts):raise ValueError('Video longer than timestamps')
            t=ts[n];n+=1
            if not scheduler.due(t):continue
            result=pose.track(frame,persist=True,tracker='bytetrack.yaml',conf=.35,imgsz=640,device=0 if device=='cuda' else 'cpu',verbose=False)[0]
            tracks=[]
            if result.boxes is not None and result.boxes.id is not None and result.keypoints is not None:
                tracks=[(int(i),b,k) for i,b,k in zip(result.boxes.id.cpu().tolist(),result.boxes.xyxy.cpu().tolist(),result.keypoints.data.cpu().tolist())]
            for v,s in sessions.items():
                count=len(tracks)
                selected=tracks
                if selector is not None:
                    selected,changed=selector.select(t,tracks,frame.shape)
                    if changed:
                        s=ImprovedSession(net,params,device,'A')
                        s.alarm.threshold=.30
                        s.alarm.confirm=.30
                        sessions[v]=s
                r=s.step(t,frame,selected)
                rows[v].append(dict(time_sec=t,people_detected=count,**r))
    finally:
        cap.release();del pose
    if n!=len(ts) or not any(rows.values()):raise ValueError('Frame count mismatch or no samples')
    output=[]
    for v,rs in rows.items():
        path=out/v;path.mkdir(exist_ok=True,parents=True)
        write_csv(path/'samples.csv',rs)
        scores=[r['score'] for r in rs if r['score'] is not None]
        events=[r['time_sec'] for r in rs if r['new_alarm']]
        cue=meta.get('action_cue_seconds')
        onset=meta.get('actual_event_onset_seconds')
        after=[t for t in events if cue is not None and t>=float(cue)]
        matched=[t for t in events if onset is not None and t>=float(onset)]
        ready=sum(r['ready'] for r in rs)
        output.append(dict(variant=v,samples=len(rs),scored_samples=len(scores),ready_samples=ready,
            coverage=round(len(scores)/len(rs),4),ready_coverage=round(ready/len(rs),4),
            unknown_fraction=round(sum(r['state'] in ('UNKNOWN','NO DATA') for r in rs)/len(rs),4),
            max_score=max(scores) if scores else '',avg_valid_keypoints=avg([r['valid_keypoints'] for r in rs]),
            unique_track_ids=len({r['track_id'] for r in rs if r['track_id'] is not None}),
            multi_person_samples=sum(r['people_detected']>1 for r in rs),
            alarm_count=len(events),alarm_times=';'.join(f'{t:.3f}' for t in events),
            first_alarm_sec=events[0] if events else '',
            pre_cue_alarm=int(any(t<float(cue) for t in events)) if cue is not None else '',
            post_cue_alarm=int(bool(after)) if cue is not None else '',
            onset_sec=onset,onset_to_first_alarm_sec=matched[0]-float(onset) if matched else '',
            prediction=int(bool(events)) if ready else '',sample_file=str((path/'samples.csv').relative_to(out.parent.parent))))
    return output

def metrics(rows):
    result=[]
    for v in dict.fromkeys(r['variant'] for r in rows):
        for scope in ('primary','all_including_slow'):
            a=[r for r in rows if r['variant']==v and (scope!='primary' or not r['excluded'])]
            for group in ('all','fall','pose','activity','P01','P02','front','side','lie_down','recovery'):
                b=[r for r in a if group=='all' or group in (r['mode'],r['person'],r['view'],r['label'])]
                if not b:continue
                scored=[r for r in b if r['prediction']!='']
                c=Counter((r['ground_truth'],r['prediction']) for r in scored)
                tn,fp,fn,tp=[c[x] for x in ((0,0),(0,1),(1,0),(1,1))]
                # No-decision positive is a miss for operational sensitivity.
                unknown_pos=sum(r['prediction']=='' and r['ground_truth']==1 for r in b)
                unknown_neg=sum(r['prediction']=='' and r['ground_truth']==0 for r in b)
                ratio=lambda x,y:round(x/y,4) if y else ''
                result.append(dict(variant=v,scope=scope,group=group,clips=len(b),scored=len(scored),TN=tn,FP=fp,FN=fn,TP=tp,
                  unknown_positive=unknown_pos,unknown_negative=unknown_neg,accuracy=ratio(tn+tp,len(b)),
                  recall=ratio(tp,tp+fn+unknown_pos),precision=ratio(tp,tp+fp),
                  f1=ratio(2*tp,2*tp+fp+fn+unknown_pos),fpr=ratio(fp,fp+tn),
                  mean_ready_coverage=avg([r['ready_coverage'] for r in b]),
                  pre_cue_positive_clips=sum(r['ground_truth']==1 and r['pre_cue_alarm']==1 for r in b),
                  post_cue_positive_clips=sum(r['ground_truth']==1 and r['post_cue_alarm']==1 for r in b)))
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--recordings',type=Path,default=HERE/'recordings')
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'models/joint9_D.pth')
    ap.add_argument('--weights',default='yolo11n-pose.pt')
    ap.add_argument('--mode',choices=['all','fall','pose','activity'],default='all')
    ap.add_argument('--variants',nargs='+',choices=VARIANTS,default=['legacy'])
    ap.add_argument('--roi',nargs=4,type=float,metavar=('X1','Y1','X2','Y2'))
    args=ap.parse_args()
    if args.roi and not (0<=args.roi[0]<args.roi[2]<=1 and 0<=args.roi[1]<args.roi[3]<=1):ap.error('ROI must be normalized xyxy')
    if not args.recordings.is_dir():raise SystemExit('Missing recordings directory: '+str(args.recordings))
    out=HERE/'webcam_eval_v04_outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    c=torch.load(args.checkpoint,map_location=device,weights_only=True)
    if c['kind']!='D' or c['version']!=VERSION:raise ValueError('Expected original v0.9 D checkpoint')
    net=JointNet('D').to(device);net.load_state_dict(c['state_dict'],strict=True);net.eval()
    params=c['params'];weights=str(ROOT/args.weights) if (ROOT/args.weights).exists() else args.weights
    (out/'run_config.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint),weights=weights,device=device,params=dict(threshold=.30,confirm_s=.30,tau=.15),variants=args.variants,roi=args.roi,excluded_label='slow_collapse_sim',development_only=True),indent=2),encoding='utf-8')
    summaries=[];errors=[];quality=[]
    paths=sorted(args.recordings.rglob('metadata.json'))
    for i,path in enumerate(paths,1):
        try:
            m=json.loads(path.read_text(encoding='utf-8'));mode=m['mode']
            if args.mode!='all' and mode!=args.mode:continue
            folder=path.parent
            base=dict(clip=str(folder.relative_to(args.recordings)),mode=mode,person=m['person'],view=m['view'],session=m['session'],label=m['label'])
            if not m.get('complete'):raise ValueError('Incomplete recording')
            gt=int(m['binary_label']) if mode=='fall' else 0
            excluded=int(mode=='fall' and str(m['label']).lower()=='slow_collapse_sim' and gt==1)
            if mode=='pose' and 'pose_summary' in m:quality.append(dict(**base,**m['pose_summary']))
            print(f'[{i}/{len(paths)}] {base["clip"]}',flush=True)
            rr=evaluate(folder,m,net,params,device,weights,out/'samples'/f'{i:04d}',args.variants,args.roi)
            summaries.extend(dict(**base,ground_truth=gt,excluded=excluded,**r) for r in rr)
        except Exception as e:
            errors.append(dict(clip=str(path.parent),error=repr(e)));print('ERROR:',e,flush=True)
        write_csv(out/'clip_results.csv',summaries);write_csv(out/'pose_quality.csv',quality);write_csv(out/'errors.csv',errors)
    mm=metrics(summaries);write_csv(out/'metrics.csv',mm)
    write_csv(out/'excluded_clips.csv',[r for r in summaries if r['excluded']])
    for r in mm:
        if r['scope']=='primary' and r['group']=='all':print(r)
    print('Saved:',out,'Errors:',len(errors))
if __name__=='__main__':main()
