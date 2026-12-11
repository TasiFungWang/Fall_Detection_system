"""Realtime v0.4 continuous: 10-second preview then unlimited monitoring.
Place beside alarm_v2.py, tracking_manager.py and realtime_joint9.py.
Not a validated safety alarm; no automatic external notifications.
"""
import argparse, csv, time, threading, json, os
try:
    import winsound
except ImportError:
    winsound = None

CAMERA_ID = 0
PREP_SECONDS = 10

def beep(freq=1200, duration=300):
    if winsound is not None:
        threading.Thread(target=winsound.Beep, args=(freq, duration), daemon=True).start()
    else:
        print("\a", end="", flush=True)
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import torch
from realtime_joint9 import ROOT, JointNet, VERSION
from alarm_v2 import ImprovedSession
from system_v04 import Scheduler, EventManager, TargetSelector, atomic_json
from posture_branch import PostureBranch
from monitor_ipc import consume_ack
from video_publish import VideoPublisher

class TrialSession:
    def __init__(self,net,params,device):
        self.net,self.params,self.device=net,params,device
        self.reset()
    def reset(self):
        self.impl=ImprovedSession(self.net,self.params,self.device,"A")
        self.impl.alarm.threshold=.30
        self.impl.alarm.confirm=.30
        self.effective=None
        self.ready=0
    @property
    def active(self):
        return self.impl.active
    def step(self,t,frame,tracks):
        r=self.impl.step(t,frame,tracks)
        self.effective=r["effective_score"]
        self.ready=r["ready"]
        return (r["score"],r["state"],bool(r["new_alarm"]),r["valid_keypoints"],
                np.array([r["short"],r["medium"],r["long"]],dtype=bool),bool(r["motion_valid"]))

def stop_requested():
    path=os.getenv("HOME_MONITOR_STOP_FILE")
    return bool(path and Path(path).exists())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,default=ROOT/"models/joint9_D.pth")
    ap.add_argument("--weights",default="yolo11n-pose.pt")
    ap.add_argument("--camera",type=int,default=CAMERA_ID)
    ap.add_argument("--prep",type=float,default=PREP_SECONDS)
    ap.add_argument("--scheduler", choices=["grid","legacy"], default="legacy")
    ap.add_argument("--tracking", choices=["baseline","adaptive"], default="baseline")
    ap.add_argument("--roi", type=float, nargs=4, metavar=("X1","Y1","X2","Y2"))
    ap.add_argument("--posture-model",type=Path,default=Path(__file__).resolve().parent/"posture_b2_outputs/posture_b2.joblib")
    ap.add_argument("--posture-threshold",type=float,default=.35)
    ap.add_argument("--no-motion",action="store_true")
    ap.add_argument("--disable-b",action="store_true")
    args=ap.parse_args()
    if not 0<=args.posture_threshold<=1: ap.error("posture threshold must be in [0,1]")
    if args.scheduler!="legacy" or args.tracking!="baseline":
        ap.error("Integrated v1 requires legacy scheduler and baseline tracking")
    branch=None
    if not args.disable_b:
        import joblib
        branch=PostureBranch(joblib.load(args.posture_model),args.posture_threshold,not args.no_motion)
    if args.roi is not None:
        x1,y1,x2,y2=args.roi
        if not (0<=x1<x2<=1 and 0<=y1<y2<=1):
            ap.error("ROI must be normalized coordinates in [0,1]")
        if args.tracking!="adaptive":
            ap.error("--roi requires --tracking adaptive")
    if args.prep < 0: ap.error("--prep must be nonnegative")
    from ultralytics import YOLO
    device="cuda" if torch.cuda.is_available() else "cpu"
    c=torch.load(args.checkpoint,map_location=device,weights_only=True)
    if c["kind"]!="D" or c["version"]!=VERSION:
        raise ValueError("Expected original v0.9 D checkpoint")
    net=JointNet("D").to(device)
    net.load_state_dict(c["state_dict"],strict=True)
    net.eval()
    params=c["params"]
    session=TrialSession(net,params,device)
    weights=ROOT/args.weights
    pose=YOLO(str(weights) if weights.exists() else args.weights)
    print("Device:",device,"Trial threshold=0.30, tau=0.15, confirm=0.30; development only")
    cap=cv2.VideoCapture(args.camera,cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera/video open failed")
    for k,v in ((cv2.CAP_PROP_FRAME_WIDTH,1280),(cv2.CAP_PROP_FRAME_HEIGHT,720),(cv2.CAP_PROP_FPS,30)):
        cap.set(k,v)
    source_fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    out=ROOT/"integrated_ab_outputs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(dict(camera=args.camera,prep=args.prep,
        threshold=.30,tau=.15,confirm=.30,checkpoint=str(args.checkpoint),
        scheduler=args.scheduler,tracking=args.tracking,roi=args.roi,
        posture_model=str(args.posture_model),posture_threshold=args.posture_threshold,posture_motion=not args.no_motion,posture_enabled=branch is not None,
        protocol="continuous, no action labels, development only"),indent=2),encoding="utf-8")
    # Preparation uses camera preview only, without feeding the model.
    deadline=time.perf_counter()+args.prep
    warned=False
    window="Integrated AB v1"
    cv2.namedWindow(window,cv2.WINDOW_NORMAL)
    print("Prepare: move into position. Start after the beep. Q quits.",flush=True)
    try:
        while time.perf_counter()<deadline:
            if stop_requested():
                cap.release(); cv2.destroyAllWindows(); return
            ok,frame=cap.read()
            if not ok: raise RuntimeError("Camera read failed during preparation")
            remaining=max(0.,deadline-time.perf_counter())
            if 0<remaining<=5 and not warned:
                beep(850,180)
                warned=True
            cv2.putText(frame,f"PREP: {remaining:.1f}s | Move into position",
                        (15,40),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,255,255),2)
            cv2.imshow(window,frame)
            if (cv2.waitKey(1)&255) in (ord("q"),ord("Q")):
                cap.release()
                cv2.destroyAllWindows()
                print("Cancelled before test.")
                return
    except BaseException:
        cap.release()
        cv2.destroyAllWindows()
        raise
    beep(1500,400)
    print("START: continuous monitoring. No time limit.",flush=True)
    start=time.perf_counter()
    scheduler=Scheduler(10,args.scheduler)
    selector=TargetSelector(args.roi) if args.tracking=="adaptive" else None
    event_path=out/"events.jsonl"
    def emit(record):
        with event_path.open("a",encoding="utf-8") as ef:
            ef.write(json.dumps(record,ensure_ascii=False)+"\n")
    event_path.touch()
    manager=EventManager(emit)
    previous_id=None
    previous_state=None
    ready_count=0
    first_sample=None
    last_sample=None
    bstate=dict(posture="UNKNOWN",posture_reason="DISABLED" if branch is None else "WAITING",
                posture_confidence=None,posture_raw="UNKNOWN",posture_track_id=None,
                posture_probabilities={},posture_motion=None,posture_ms=0.)
    bcounts={}
    bms=[]
    publish_failures=0
    def publish(t):
        nonlocal publish_failures
        ok=atomic_json(out/"system_state.json",dict(time_sec=round(t,4),
            ai_state=state,score=score,effective_score=session.effective,
            track_id=session.active,ready=bool(session.ready),running=True,
            **bstate,**manager.snapshot()))
        publish_failures+=int(not ok)
    frame_no=0
    result=None
    score=None
    state="WAITING"
    valid=0
    masks=np.zeros(3,bool)
    q=False
    video=VideoPublisher(out)
    last_ack_poll=0.
    sample_count=0
    events=0
    last_frame_time=None
    fps=0.
    stop_reason="camera_end"
    try:
        with (out/"samples.csv").open("w",newline="",encoding="utf-8-sig") as f:
            log=csv.writer(f)
            log.writerow(["time_sec","track_id","score","state","new_alarm","valid_keypoints","short","medium","long","motion_valid","effective_score","ready","alarm_active","event_id","incident_count","candidate_count","posture","posture_raw","posture_confidence","posture_reason","posture_track_id","posture_ms","posture_probabilities","posture_motion"])
            while True:
                if stop_requested():
                    stop_reason="launcher_stop"; break
                ok,frame=cap.read()
                if not ok: break
                t=time.perf_counter()-start
                frame_no+=1
                if last_frame_time is not None:
                    instant=1/max(t-last_frame_time,1e-6)
                    fps=instant if fps==0 else .9*fps+.1*instant
                last_frame_time=t
                # Causal sampling; grid uses actual timestamps and skips missed slots.
                if scheduler.due(t):
                    result=pose.track(frame,persist=True,tracker="bytetrack.yaml",conf=.35,imgsz=640,device=0 if device=="cuda" else "cpu",verbose=False)[0]
                    tracks=[]
                    if result.boxes is not None and result.boxes.id is not None and result.keypoints is not None:
                        tracks=[(int(i),b,k) for i,b,k in zip(result.boxes.id.cpu().tolist(),result.boxes.xyxy.cpu().tolist(),result.keypoints.data.cpu().tolist())]
                    candidate_count=len(tracks)
                    if selector is not None:
                        tracks,changed=selector.select(t,tracks,frame.shape)
                        if changed:
                            session.reset()
                        # Never feed another person's history to the model.
                    score,state,event,valid,masks,q=session.step(t,frame,tracks)
                    if first_sample is None: first_sample=t
                    last_sample=t
                    ready_count+=int(bool(session.ready))
                    if session.active!=previous_id:
                        emit(dict(time_sec=t,event="TRACK_CHANGE",previous_id=previous_id,track_id=session.active))
                        previous_id=session.active
                    if state!=previous_state and (state=="UNKNOWN" or previous_state=="UNKNOWN"):
                        emit(dict(time_sec=t,event="AI_STATE",state=state,previous_state=previous_state))
                    previous_state=state
                    manager.update(t,state,event,session.active,score)
                    # A event is committed before B runs; B cannot modify A state.
                    if branch is not None:
                        bstate=branch.step(t,tracks,session.active)
                    bcounts[bstate["posture"]]=bcounts.get(bstate["posture"],0)+1
                    bms.append(bstate["posture_ms"])
                    publish(t)
                    sample_count+=1
                    log.writerow([round(t,4),session.active,"" if score is None else round(score,6),state,int(event),valid,*map(int,masks),int(q),session.effective,session.ready,int(manager.id is not None),manager.id,manager.count,candidate_count,bstate["posture"],bstate["posture_raw"],bstate["posture_confidence"],bstate["posture_reason"],bstate["posture_track_id"],bstate["posture_ms"],json.dumps(bstate["posture_probabilities"]),json.dumps(bstate["posture_motion"])])
                    f.flush()
                    if event:
                        events+=1
                        print(f"FALL event at {t:.2f}s, ID={session.active}, score={score:.3f}",flush=True)
                    # Only display frames on which skeleton was actually inferred.
                    img=result.plot()
                    lines=[f"AB v1 | {device} | ID: {session.active}",
                           f"{state} | score: {'N/A' if score is None else format(score,'.3f')}",
                           f"Keypoints: {valid}/17 | windows: {masks.astype(int).tolist()}",
                           f"Time: {t:.1f}s | Capture FPS: {fps:.1f} | Alarms: {events}",
                           f"Effective score: {session.effective if session.effective is not None else 'N/A'}",
                           f"SYSTEM ALARM: {'ON' if manager.id else 'OFF'} | Incidents: {manager.count}",
                           f"B: {bstate['posture']} | score: {bstate['posture_confidence'] if bstate['posture_confidence'] is not None else 'N/A'}",
                           f"B raw: {bstate['posture_raw']} | {bstate['posture_reason']}",
                           "A acknowledge | Q quit"]
                    for i,line in enumerate(lines):
                        color=(0,0,255) if i==5 and manager.id else {"FALL":(0,0,255),"SUSPECTED":(0,200,255),"UNKNOWN":(180,180,180)}.get(state,(0,255,0))
                        if i in (6,7): color=(255,220,80) if bstate["posture"]!="UNKNOWN" else (0,220,255)
                        cv2.putText(img,line,(15,30+30*i),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
                    if manager.id is not None:
                        cv2.rectangle(img,(0,0),(img.shape[1]-1,img.shape[0]-1),(0,0,255),6)
                    cv2.imshow(window,img)
                    video.offer(img)
                if t-last_ack_poll>=.2:
                    last_ack_poll=t
                    consume_ack(out,manager,state,t,publish)
                key=cv2.waitKey(1)&255
                if key in (ord("a"),ord("A")):
                    # Do not reset AI evidence or clear a still-active FALL.
                    if state!="FALL":
                        manager.acknowledge(t)
                        publish(t)
                    else:
                        print("Acknowledgement blocked while AI state is FALL.",flush=True)
                if key in (ord("q"),ord("Q")):
                    stop_reason="quit"
                    break
    except KeyboardInterrupt:
        stop_reason="keyboard_interrupt"
    except Exception:
        stop_reason="error"
        raise
    finally:
        video.close()
        cap.release()
        cv2.destroyAllWindows()
        duration=time.perf_counter()-start
        manager.finish(duration)
        atomic_json(out/"summary.json",dict(duration_sec=round(duration,3),samples=sample_count,
            alarm_events=events,ready_samples=ready_count,coverage=ready_count/max(1,sample_count),
            sample_hz=(sample_count-1)/(last_sample-first_sample) if sample_count>1 and last_sample>first_sample else 0,
            skipped_slots=scheduler.skipped,stop_reason=stop_reason,posture_counts=bcounts,posture_coverage=1-bcounts.get("UNKNOWN",0)/max(1,sample_count) if sample_count else 0,posture_ms_mean=float(np.mean(bms)) if bms else 0,posture_ms_p95=float(np.percentile(bms,95)) if bms else 0,state_publish_failures=publish_failures,**manager.snapshot()))
        atomic_json(out/"system_state.json",dict(time_sec=round(duration,4),running=False,
            ai_state="STOPPED",posture="UNKNOWN",posture_reason="STOPPED",stop_reason=stop_reason,**manager.snapshot()))
    print("Saved:",out/"samples.csv")
    print("Alarm events:",events)
    beep(550,250)

if __name__=="__main__":
    main()
