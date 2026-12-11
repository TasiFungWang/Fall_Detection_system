"""Independent continuous posture test. No fall alarms; Q quits."""
import argparse,time,csv,json
from pathlib import Path
from datetime import datetime
from collections import deque
import numpy as np
from posture_features import VERSION,Window,select
def main():
    import cv2,torch,joblib
    from ultralytics import YOLO
    base=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser()
    ap.add_argument("--camera",type=int,default=0)
    ap.add_argument("--prep",type=float,default=10)
    ap.add_argument("--model",type=Path,default=base/"posture_b2_outputs/posture_b2.joblib")
    ap.add_argument("--weights",default=str(base.parent/"yolo11n-pose.pt"))
    a=ap.parse_args()
    bundle=joblib.load(a.model)
    if bundle["version"]!=VERSION: raise ValueError("Incompatible feature version")
    model=bundle["model"]; threshold=float(bundle.get("threshold",.45)); pose=YOLO(a.weights)
    if set(model.classes_)!={"standing","walking","sitting","bending","squatting","lying"}: raise ValueError("Expected B2 six-class model")
    device=0 if torch.cuda.is_available() else "cpu"
    cap=cv2.VideoCapture(a.camera,cv2.CAP_MSMF)
    if not cap.isOpened(): cap.release();raise RuntimeError("Camera open failed")
    for prop,val in [(cv2.CAP_PROP_FRAME_WIDTH,1280),(cv2.CAP_PROP_FRAME_HEIGHT,720),(cv2.CAP_PROP_FPS,30)]: cap.set(prop,val)
    out=base/"posture_b2_realtime"/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    win=Window(); active=None; missing=None; next_t=0.; history=deque(maxlen=3)
    deadline=time.perf_counter()+a.prep; start=None; label="UNKNOWN"; conf=0.; n=0
    try:
        with (out/"samples.csv").open("w",newline="",encoding="utf-8-sig") as f:
            log=csv.writer(f);log.writerow(["time_sec","track_id","label","confidence","raw_label"])
            while True:
                ok,frame=cap.read()
                if not ok: break
                now=time.perf_counter()
                if now<deadline:
                    cv2.putText(frame,f"PREP {deadline-now:.1f}s",(15,40),0,1,(0,255,255),2)
                    cv2.imshow("Posture B2",frame)
                else:
                    if start is None:
                        start=now
                        try:
                            import winsound
                            winsound.MessageBeep()
                        except Exception: pass
                    t=now-start
                    if t>=next_t:
                        next_t=t+.1-1e-6
                        r=pose.track(frame,persist=True,tracker="bytetrack.yaml",conf=.35,imgsz=640,device=device,verbose=False)[0]
                        target=select(r,active);raw="UNKNOWN"; label="UNKNOWN";conf=0.
                        if target is None:
                            if missing is None: missing=t
                            if t-missing>.5:active=None
                            win.reset();history.clear()
                        else:
                            new_id,b,k=target;missing=None
                            if active!=new_id: history.clear()
                            active=new_id
                            x=win.step(t,k,b,active)
                            if x is None:history.clear()
                            else:
                                pr=model.predict_proba(x[None])[0];raw=model.classes_[pr.argmax()]
                                history.append(pr); avg=np.mean(history,axis=0);conf=float(avg.max())
                                if conf>=threshold: label=model.classes_[avg.argmax()]
                        log.writerow([round(t,4),active,label,round(conf,5),raw]);f.flush();n+=1
                        img=r.plot()
                        cv2.putText(img,f"B2: {label} | score {conf:.2f} | ID {active}",(12,35),0,.8,(0,255,0) if label!="UNKNOWN" else (0,255,255),2)
                        cv2.putText(img,f"Time {t:.1f}s | Q quit",(12,70),0,.7,(255,255,255),2)
                        cv2.imshow("Posture B2",img)
                if cv2.waitKey(1)&255 in (ord("q"),ord("Q")):break
    finally:
        cap.release();cv2.destroyAllWindows()
        (out/"summary.json").write_text(json.dumps(dict(samples=n,protocol="unlabelled continuous development test"),indent=2))
        print("Saved:",out)
if __name__=="__main__":main()
