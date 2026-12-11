"""Shared Windows camera recorder. Run one of the three entry scripts."""
import argparse, csv, json, time, uuid, winsound
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import cv2

POSES = ["standing","walking","sitting","bending","squatting","side_lying","supine_lying","recovery"]
ACTIVITIES = POSES[:7]+["prone_lying","kneeling","sit_down","stand_up","lie_down","get_up"]
EVENTS = ["forward_sim","backward_sim","left_sim","right_sim","slow_collapse_sim","seated_collapse_sim",
          "standing","walking","sit_down","quick_sit","bending","squatting","kneeling","lie_down","rolling","get_up","exit_frame","occlusion"]
TONES = {"prepare":[(850,300)],"start":[(1500,150),(1500,150)],"action":[(1100,450)],
         "end":[(480,220),(480,220)],"abort":[(350,500)]}
def beep(kind):
    try:
        for f,d in TONES[kind]:
            winsound.Beep(f,d)
            time.sleep(.06)
    except RuntimeError:
        winsound.MessageBeep()

def main(mode):
    labels={"pose":POSES,"activity":ACTIVITIES,"fall":EVENTS}[mode]
    ap=argparse.ArgumentParser()
    ap.add_argument("--person",required=True,help="P01 or P02")
    ap.add_argument("--view",required=True,choices=["front","oblique","side"])
    ap.add_argument("--session",default="S01")
    ap.add_argument("--split",choices=["development","holdout"],default="holdout" if mode=="fall" else "development")
    ap.add_argument("--camera",type=int,default=1)
    ap.add_argument("--seconds",type=float,default={"pose":7,"activity":7,"fall":15}[mode])
    ap.add_argument("--prep",type=float,default=4)
    ap.add_argument("--height",default="unknown",help="camera height in metres")
    ap.add_argument("--distance",default="unknown",help="distance in metres")
    args=ap.parse_args()
    if args.seconds<=0 or args.prep<0 or (mode=="fall" and args.seconds<=5):
        ap.error("invalid duration")
    for value in [args.person,args.session]:
        if not value or not all(c.isalnum() or c in "-_" for c in value):
            ap.error("person/session must contain only letters, digits, _ or -")
    out=Path(__file__).resolve().parent/"recordings"/mode/args.person/args.view/args.session
    out.mkdir(parents=True,exist_ok=True)
    model=None
    if mode=="pose":
        import torch
        import numpy as np
        from ultralytics import YOLO
        model=YOLO("yolo11n-pose.pt")
        device=0 if torch.cuda.is_available() else "cpu"
    cap=cv2.VideoCapture(args.camera,cv2.CAP_MSMF)
    audio=ThreadPoolExecutor(max_workers=1)
    clip=None
    phase="idle"
    selected=None
    deadline=0
    bank=0
    counts={}
    prev=time.perf_counter()
    fps=0
    def finish(complete,reason):
        nonlocal clip,phase
        if clip is None:
            phase="idle"; return
        for w in clip["writers"].values(): w.release()
        clip["file"].close()
        meta=clip["meta"]
        meta.update(complete=complete,reason=reason,frames=clip["frames"],
                    elapsed_seconds=round(time.perf_counter()-clip["start"],4),
                    action_cue_seconds=clip["cue"],
                    actual_event_onset_seconds=None,actual_event_end_seconds=None,
                    annotation_status="unreviewed")
        if mode=="pose":
            rows=clip["stats"]
            n=len(rows)
            ids={r[3] for r in rows if r[3]>=0}
            det=sum(r[0] for r in rows)
            meta["pose_summary"]={"detection_rate_percent":100*det/max(n,1),
                "avg_valid_keypoints":sum(r[1] for r in rows)/max(n,1),
                "avg_lower_keypoints":sum(r[2] for r in rows)/max(n,1),
                "unique_track_ids":len(ids),"avg_fps":sum(r[4] for r in rows)/max(n,1)}
            with (clip["dir"]/"pose_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
                dw=csv.DictWriter(f,fieldnames=["pose","frames",*meta["pose_summary"],"complete"])
                dw.writeheader();dw.writerow({"pose":meta["label"],"frames":n,**meta["pose_summary"],"complete":complete})
        (clip["dir"]/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        with (out/"manifest.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps({"clip":str(clip["dir"].relative_to(out)),**meta})+"\n")
        print("Saved:",clip["dir"],"complete:",complete,flush=True)
        if complete: counts[meta["label"]]=counts.get(meta["label"],0)+1
        clip=None;phase="idle"
        audio.submit(beep,"end" if complete else "abort")
    def begin(frame,now):
        nonlocal clip,phase,deadline
        label=labels[selected]
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_"+uuid.uuid4().hex[:6]
        folder=out/label/stamp
        folder.mkdir(parents=True)
        h,w=frame.shape[:2]
        writers={}
        f=None
        try:
            for name in (["raw","annotated"] if mode=="pose" else ["raw"]):
                wr=cv2.VideoWriter(str(folder/(name+".mp4")),cv2.VideoWriter_fourcc(*"mp4v"),30,(w,h))
                writers[name]=wr
                if not wr.isOpened(): raise RuntimeError("VideoWriter failed: "+name)
            f=(folder/"frames.csv").open("w",newline="",encoding="utf-8-sig")
            cw=csv.writer(f)
            header=["frame","capture_time_sec"]
            if mode=="pose":
                header+=["detected","track_id","valid_keypoints","lower_keypoints","fps","inference_ms","bbox_w_h","persons"]
                header += [f"kp{i}_{axis}" for i in range(17) for axis in ("x","y","conf")]
            cw.writerow(header)
            meta={"mode":mode,"person":args.person,"view":args.view,"session":args.session,"split":args.split,
                  "label":label,"binary_label":int(selected<6) if mode=="fall" else None,
                  "simulated":bool(selected<6) if mode=="fall" else False,
                  "camera_height_m":args.height,"distance_m":args.distance,
                  "width":w,"height":h,"nominal_video_fps":30,"requested_seconds":args.seconds,
                  "timestamp_source":"host monotonic clock after camera read",
                  "complete":False}
            (folder/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
            clip={"dir":folder,"writers":writers,"file":f,"csv":cw,"meta":meta,"start":now,
                  "frames":0,"stats":[],"cue":None}
        except BaseException:
            for wr in writers.values():wr.release()
            if f:f.close()
            raise
        phase="record";deadline=now+args.seconds
        audio.submit(beep,"start")
    try:
        if not cap.isOpened(): raise RuntimeError("Cannot open camera")
        for prop,val in [(cv2.CAP_PROP_FRAME_WIDTH,1280),(cv2.CAP_PROP_FRAME_HEIGHT,720),(cv2.CAP_PROP_FPS,30)]:
            cap.set(prop,val)
        print("Camera:",cap.getBackendName(),cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print("1-9 choose label; B changes bank; X cancels; Q quits. Focus preview.")
        for i,label in enumerate(labels):print(f"Bank {i//9+1}, key {i%9+1}: {label}")
        print("Output:",out,flush=True)
        audio.submit(beep,"prepare")
        while True:
            ok,frame=cap.read()
            now=time.perf_counter()
            if not ok:
                finish(False,"camera_read_failed")
                break
            fps=.9*fps+.1/max(now-prev,1e-6);prev=now
            if phase=="prepare" and now>=deadline:begin(frame,now)
            if phase=="record" and now>=deadline:finish(True,"duration_complete")
            if phase=="record" and mode=="fall" and clip["cue"] is None and now-clip["start"]>=5:
                clip["cue"]=round(now-clip["start"],4);audio.submit(beep,"action")
            display=frame.copy()
            row=[]
            if model is not None:
                result=model.track(frame,persist=True,tracker="bytetrack.yaml",device=device,imgsz=640,verbose=False)[0]
                display=result.plot()
                det=0;tid=-1;valid=lower=0;ratio=0.;persons=0
                kp=np.zeros((17,3),dtype=float)
                if result.boxes is not None:
                    persons=len(result.boxes)
                if persons and result.keypoints is not None and result.keypoints.conf is not None and len(result.keypoints.conf)==persons:
                    boxes=result.boxes.xyxy.cpu().numpy()
                    i=int(np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])))
                    kp[:,:2]=result.keypoints.xy[i].cpu().numpy()
                    kp[:,2]=result.keypoints.conf[i].cpu().numpy()
                    det=1;valid=int((kp[:,2]>=.5).sum());lower=int((kp[11:,2]>=.5).sum())
                    x1,y1,x2,y2=boxes[i];ratio=float((x2-x1)/max(y2-y1,1))
                    if result.boxes.id is not None:tid=int(result.boxes.id[i].item())
                row=[det,tid,valid,lower,round(fps,2),round(result.speed.get("inference",0),3),ratio,persons,*kp.flatten().tolist()]
                cv2.putText(display,f"KP {valid}/17 | lower {lower}/6 | ID {tid}",(12,92),0,.65,(0,255,0),2)
            if phase=="record":
                clip["writers"]["raw"].write(frame)
                if model is not None:
                    clip["writers"]["annotated"].write(display)
                    clip["stats"].append((det,valid,lower,tid,fps))
                clip["csv"].writerow([clip["frames"],round(now-clip["start"],6),*row])
                clip["frames"]+=1
            name=labels[selected] if selected is not None else "-"
            left=max(0,deadline-now) if phase!="idle" else 0
            color=(0,0,255) if phase=="record" else (0,255,255)
            cv2.putText(display,f"{phase.upper()} {name} {left:.1f}s | FPS {fps:.1f}",(12,30),0,.75,color,2)
            cv2.putText(display,f"Bank {bank+1} | completed {sum(counts.values())} | B bank X cancel Q quit",(12,60),0,.6,color,2)
            for j,label in enumerate(labels[bank*9:bank*9+9]):
                cv2.putText(display,f"{j+1}: {label} ({counts.get(label,0)})",(12,display.shape[0]-15-22*(min(9,len(labels)-bank*9)-1-j)),0,.55,(0,255,255),2)
            cv2.imshow("Dataset recorder - "+mode,display)
            key=cv2.waitKey(1)&255
            if key==ord("q"):finish(False,"user_quit");break
            if key==ord("x"):
                if clip is not None:finish(False,"user_cancel")
                else:phase="idle"
            if phase=="idle":
                if key==ord("b"):bank=(bank+1)%((len(labels)+8)//9)
                elif ord("1")<=key<=ord("9"):
                    index=bank*9+key-ord("1")
                    if index<len(labels):
                        selected=index;phase="prepare";deadline=time.perf_counter()+args.prep
                        audio.submit(beep,"prepare")
                        print("Prepare:",labels[index],flush=True)
    except KeyboardInterrupt:
        finish(False,"keyboard_interrupt")
    finally:
        if clip is not None:finish(False,"exception")
        cap.release();cv2.destroyAllWindows();audio.shutdown(wait=True)
    print("Completed:",counts)
