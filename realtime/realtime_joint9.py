"""Realtime v0.1: use original v0.9 D preprocessing and checkpoint.
Place under FallDetection/realtime/ or project root. Q quits, R resets.
"""
import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if not (ROOT / "joint9_model.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from joint9_model import JointNet
from joint9_data import VERSION, crop, motion, STEPS, MOTION_DIM, RGB_DIM
from ms6_features import MultiBuffer, TOTAL, DIM
from cv5_alarm import AdaptiveAlarm

class Session:
    def __init__(self, net, params, device):
        self.net, self.params, self.device = net, params, device
        self.reset()
    def reset(self):
        self.active = None
        self.seen = -float("inf")
        self.clear_segment()
    def clear_segment(self):
        self.buf = MultiBuffer()
        self.hist = deque(maxlen=STEPS)
        self.prev = self.pt = self.old = self.last = None
        self.alarm = AdaptiveAlarm(**self.params)
    def step(self, t, frame, tracks):
        # Same single-person selection as joint9_data.extract.
        by = {i: (b,k) for i,b,k in tracks}
        if self.active not in by and t-self.seen > .5 and tracks:
            self.active = max(tracks,key=lambda r:max(0,r[1][2]-r[1][0])*max(0,r[1][3]-r[1][1]))[0]
            self.clear_segment()
        if self.last is not None and t-self.last > .25:
            self.clear_segment()
        self.last = t
        x = np.zeros((TOTAL,DIM),np.float32)
        m = np.zeros(3,bool)
        g = np.zeros(MOTION_DIM,np.float32)
        q = False
        valid = 0
        if self.active in by:
            self.seen = t
            b,k = by[self.active]
            valid = int((np.asarray(k)[:,2] >= .5).sum())
            z = self.buf.update(t,b,k)
            if z is not None:
                x,m = z
            roi = crop(frame,b,1.15)
            ctx = crop(frame,b,1.8)
            if roi is not None and ctx is not None:
                small = cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(32,32))
                h,w = frame.shape[:2]
                g = motion(np.asarray(b)/[w,h,w,h],self.prev,t,self.pt,small,self.old)
                self.prev,self.pt,self.old = g,t,small
                q = True
        self.hist.append((g,q))
        gh = np.zeros((STEPS,MOTION_DIM),np.float32)
        qh = np.zeros(STEPS,bool)
        for j,(a,b) in enumerate(self.hist,start=STEPS-len(self.hist)):
            if b:
                gh[j] = a
                qh[j] = True
        if not (m.any() or q):
            return None,"NO DATA",False,valid,m,q
        # D has no RGB branch. Placeholder never used by its forward().
        r = np.zeros((STEPS,RGB_DIM),np.float32)
        args = [torch.as_tensor(a[None],device=self.device) for a in (x,m,r,gh,qh)]
        with torch.inference_mode():
            score = float(self.net(*args).sigmoid().item())
        state,event = self.alarm.update(t,score,0.)
        return score,state,event,valid,m,q

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,default=ROOT/"models/joint9_D.pth")
    ap.add_argument("--weights",default="yolo11n-pose.pt")
    ap.add_argument("--camera",type=int,default=0)
    ap.add_argument("--video",type=Path,help="Optional raw unannotated video instead of webcam")
    args=ap.parse_args()
    from ultralytics import YOLO
    device="cuda" if torch.cuda.is_available() else "cpu"
    c=torch.load(args.checkpoint,map_location=device,weights_only=True)
    if c["kind"]!="D" or c["version"]!=VERSION:
        raise ValueError("Expected original v0.9 D checkpoint")
    net=JointNet("D").to(device)
    net.load_state_dict(c["state_dict"],strict=True)
    net.eval()
    params=c["params"]
    session=Session(net,params,device)
    weights=ROOT/args.weights
    pose=YOLO(str(weights) if weights.exists() else args.weights)
    print("Device:",device,"Alarm parameters:",params)
    cap=cv2.VideoCapture(str(args.video)) if args.video else cv2.VideoCapture(args.camera,cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera/video open failed")
    if not args.video:
        for k,v in ((cv2.CAP_PROP_FRAME_WIDTH,1280),(cv2.CAP_PROP_FRAME_HEIGHT,720),(cv2.CAP_PROP_FPS,30)):
            cap.set(k,v)
    source_fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    out=ROOT/"realtime_outputs"/datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True,exist_ok=True)
    # Start time after initial setup; no duplicate frames or future interpolation.
    start=time.perf_counter()
    next_t=0.
    frame_no=0
    result=None
    score=None
    state="WAITING"
    valid=0
    masks=np.zeros(3,bool)
    q=False
    sample_count=0
    try:
        with (out/"samples.csv").open("w",newline="",encoding="utf-8-sig") as f:
            log=csv.writer(f)
            log.writerow(["time_sec","track_id","score","state","new_alarm","valid_keypoints","short","medium","long","motion_valid"])
            while True:
                ok,frame=cap.read()
                if not ok: break
                t=frame_no/source_fps if args.video else time.perf_counter()-start
                frame_no+=1
                # Same causal sampling rule used by joint9_data.extract.
                if t+1e-8>=next_t:
                    next_t=t+.1-1e-6
                    result=pose.track(frame,persist=True,tracker="bytetrack.yaml",conf=.35,imgsz=640,device=0 if device=="cuda" else "cpu",verbose=False)[0]
                    tracks=[]
                    if result.boxes is not None and result.boxes.id is not None and result.keypoints is not None:
                        tracks=[(int(i),b,k) for i,b,k in zip(result.boxes.id.cpu().tolist(),result.boxes.xyxy.cpu().tolist(),result.keypoints.data.cpu().tolist())]
                    score,state,event,valid,masks,q=session.step(t,frame,tracks)
                    sample_count+=1
                    log.writerow([round(t,4),session.active,"" if score is None else round(score,6),state,int(event),valid,*map(int,masks),int(q)])
                    if event:
                        print(f"FALL event at {t:.2f}s, ID={session.active}, score={score:.3f}",flush=True)
                    # Only display frames on which skeleton was actually inferred.
                    img=result.plot()
                    lines=[f"v0.9 D | {device} | ID: {session.active}",
                           f"{state} | score: {'N/A' if score is None else format(score,'.3f')}",
                           f"Keypoints: {valid}/17 | windows: {masks.astype(int).tolist()}",
                           f"Samples: {sample_count} | Q quit / R reset"]
                    for i,line in enumerate(lines):
                        cv2.putText(img,line,(15,30+30*i),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255) if state=="FALL" else (0,255,0),2)
                    cv2.imshow("Realtime Fall Detection v0.1",img)
                key=cv2.waitKey(1)&255
                if key==ord("q"):break
                if key==ord("r"):
                    session.reset()
                    print("Manual reset")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Saved:",out/"samples.csv")

if __name__=="__main__":
    main()
