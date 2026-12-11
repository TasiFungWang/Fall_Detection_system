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

def evaluate(folder, meta, net, params, device, weights, out):
    timestamps = read_rows(folder/'frames.csv')
    ts = [float(r['capture_time_sec']) for r in timestamps]
    if not ts or any(not math.isfinite(t) for t in ts) or any(b<=a for a,b in zip(ts,ts[1:])):
        raise ValueError('Invalid frame timestamps')
    if any(int(r['frame'])!=i for i,r in enumerate(timestamps)):
        raise ValueError('Frame indices not contiguous')
    # New tracker and recurrent buffers for each independent clip.
    pose = YOLO(weights)
    session = Session(net, params, device)
    cap = cv2.VideoCapture(str(folder/'raw.mp4'))
    if not cap.isOpened():
        cap.release(); raise RuntimeError('Cannot open raw.mp4')
    rows=[]; next_t=0.; n=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            if n>=len(ts): raise ValueError('More video frames than timestamp rows')
            t=ts[n]; n+=1
            if t+1e-8<next_t: continue
            next_t=t+.1-1e-6
            result=pose.track(frame,persist=True,tracker='bytetrack.yaml',conf=.35,imgsz=640,device=0 if device=='cuda' else 'cpu',verbose=False)[0]
            tracks=[]
            if result.boxes is not None and result.boxes.id is not None and result.keypoints is not None:
                tracks=[(int(i),b,k) for i,b,k in zip(result.boxes.id.cpu().tolist(),result.boxes.xyxy.cpu().tolist(),result.keypoints.data.cpu().tolist())]
            score,state,event,valid,masks,q=session.step(t,frame,tracks)
            rows.append(dict(time_sec=t,track_id=session.active,score=score,state=state,new_alarm=int(event),valid_keypoints=valid,short=int(masks[0]),medium=int(masks[1]),long=int(masks[2]),motion_valid=int(q)))
    finally:
        cap.release()
        del pose
    if n!=len(ts) or not rows: raise ValueError(f'Frame count mismatch: video={n}, timestamps={len(ts)}')
    write_csv(out,rows)
    scores=[r['score'] for r in rows if r['score'] is not None]
    events=[r['time_sec'] for r in rows if r['new_alarm']]
    coverage=len(scores)/len(rows)
    cue=meta.get('action_cue_seconds')
    onset=meta.get('actual_event_onset_seconds')
    # Cue is not onset. Do not count an early-only alarm as a confirmed event match.
    after=[t for t in events if cue is not None and t>=cue]
    matched=[t for t in events if onset is not None and t>=onset]
    return dict(samples=len(rows), scored_samples=len(scores), coverage=round(coverage,4), max_score=max(scores) if scores else '', mean_score=avg(scores), avg_valid_keypoints=avg([r['valid_keypoints'] for r in rows]), unique_track_ids=len({r['track_id'] for r in rows if r['track_id'] is not None}), alarm_count=len(events), alarm_times=';'.join(f'{t:.3f}' for t in events), first_alarm_sec=events[0] if events else '', pre_cue_alarm=int(any(t<cue for t in events)) if cue is not None else '', first_post_cue_alarm_sec=after[0] if after else '', onset_sec=onset, onset_to_first_alarm_sec=matched[0]-onset if matched else '', prediction=int(bool(events)) if scores else '', review_status='ok' if scores else 'no_data')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--recordings',type=Path,default=HERE/'recordings'); ap.add_argument('--checkpoint',type=Path,default=ROOT/'models/joint9_D.pth'); ap.add_argument('--weights',default='yolo11n-pose.pt'); ap.add_argument('--mode',choices=['all','fall','pose','activity'],default='all'); args=ap.parse_args()
    if not args.recordings.is_dir(): raise SystemExit('Missing recordings directory: '+str(args.recordings))
    out=HERE/'webcam_eval_outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True); (out/'samples').mkdir()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    c=torch.load(args.checkpoint,map_location=device,weights_only=True)
    if c['kind']!='D' or c['version']!=VERSION: raise ValueError('Expected v0.9 D checkpoint')
    net=JointNet('D').to(device); net.load_state_dict(c['state_dict'],strict=True); net.eval()
    params=c['params']; weights=str(ROOT/args.weights) if (ROOT/args.weights).exists() else args.weights
    (out/'run_config.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint),weights=weights,device=device,params=params),indent=2,default=str),encoding='utf-8')
    paths=sorted(args.recordings.rglob('metadata.json')); summaries=[]; quality=[]; errors=[]
    for i,path in enumerate(paths,1):
        try:
            m=json.loads(path.read_text(encoding='utf-8')); mode=m['mode']; folder=path.parent
            if args.mode!='all' and mode!=args.mode: continue
            base=dict(clip=str(folder.relative_to(args.recordings)),mode=mode,person=m['person'],view=m['view'],session=m['session'],label=m['label'],original_split=m.get('split'),complete=m.get('complete'),action_cue_seconds=m.get('action_cue_seconds'))
            if not m.get('complete'): errors.append(dict(**base,error='Incomplete recording')); continue
            if mode=='pose' and 'pose_summary' in m: quality.append(dict(**base,**m['pose_summary']))
            if mode=='fall': gt=int(m['binary_label'])
            elif mode in ('pose','activity'): gt=0
            else: raise ValueError('Unknown mode')
            print(f'[{i}/{len(paths)}] {base["clip"]}',flush=True)
            row=dict(**base,ground_truth=gt,sample_file=f'samples/{i:04d}.csv')
            row.update(evaluate(folder,m,net,params,device,weights,out/row['sample_file']))
            summaries.append(row)
            write_csv(out/'clip_results.csv',summaries)
        except Exception as e:
            errors.append(dict(clip=str(path.parent),error=repr(e))); print('ERROR:',e,flush=True)
        write_csv(out/'pose_quality.csv',quality); write_csv(out/'errors.csv',errors)
    # Clip-level alarm presence, not temporally verified fall-event recall.
    metrics=[]
    for group in ('all','fall','pose','activity'):
        a=[r for r in summaries if group=='all' or r['mode']==group]
        b=[r for r in a if r['prediction']!='']; counts=Counter((r['ground_truth'],r['prediction']) for r in b)
        tn,fp,fn,tp=[counts[x] for x in [(0,0),(0,1),(1,0),(1,1)]]
        ratio=lambda x,y:round(x/y,4) if y else ''
        metrics.append(dict(group=group,clips=len(a),scored=len(b),no_data=len(a)-len(b),TN=tn,FP=fp,FN=fn,TP=tp,accuracy_scored=ratio(tp+tn,len(b)),recall=ratio(tp,tp+fn),precision=ratio(tp,tp+fp),f1=ratio(2*tp,2*tp+fp+fn),fpr=ratio(fp,fp+tn)))
    write_csv(out/'metrics.csv',metrics)
    print('Saved:',out,'Errors:',len(errors))
    for m in metrics: print(m)
if __name__=='__main__': main()
