"""Automatic single-person pose test. Windows / OpenCV / YOLO11."""
import csv
import time
import math
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import cv2
import numpy as np
import torch
from ultralytics import YOLO

CAMERA_ID = 0
WIDTH, HEIGHT, CAMERA_FPS = 1280, 720, 30
IMAGE_SIZE = 640
PREP_SECONDS = 20
TEST_SECONDS = 10
KEYPOINT_CONF = 0.5
SAVE_VIDEO = True
VIDEO_FPS = 15
POSES = [
    ('Standing', 'Stand upright, full body visible'),
    ('Walking', 'Walk within camera view'),
    ('Sitting', 'Sit on a chair'),
    ('Bending', 'Bend forward safely'),
    ('Squatting', 'Squat within your comfort range'),
    ('Side Lying', 'Lie on your side on a mat'),
    ('Supine Lying', 'Lie on your back on a mat'),
    ('Recovery', 'Start lying; slowly get up during RECORD'),
]
KEYPOINT_NAMES = ['nose','left_eye','right_eye','left_ear','right_ear',
 'left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist',
 'right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']


def beep(record):
    # Nonblocking sound on Windows; visual countdown is always available.
    try:
        import winsound
        winsound.PlaySound('SystemAsterisk' if record else 'SystemExclamation',
                           winsound.SND_ALIAS | winsound.SND_ASYNC)
    except (ImportError, RuntimeError):
        pass


def phase_at(elapsed):
    cycle = PREP_SECONDS + TEST_SECONDS
    index = int(elapsed // cycle)
    if index >= len(POSES):
        return None
    offset = elapsed - index * cycle
    recording = offset >= PREP_SECONDS
    remaining = (cycle if recording else PREP_SECONDS) - offset
    return index, recording, remaining


def main():
    root = Path(__file__).resolve().parent
    out = root / 'pose_test_outputs' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    weights = next((p for p in [root/'yolo11n-pose.pt', root.parent/'models'/'yolo11n-pose.pt', root.parent/'yolo11n-pose.pt'] if p.is_file()), 'yolo11n-pose.pt')
    model = YOLO(str(weights))
    cuda = torch.cuda.is_available()
    device = 0 if cuda else 'cpu'
    print('Device:', torch.cuda.get_device_name(0) if cuda else 'CPU')
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_MSMF)
    writer = None
    stats = defaultdict(list)
    completed = False
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        # Warm up camera and model before starting the first countdown.
        for _ in range(10):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera warmup failed')
        model.track(frame, persist=True, tracker='bytetrack.yaml', device=device, imgsz=IMAGE_SIZE, verbose=False)
        print('Camera:', frame.shape[1], 'x', frame.shape[0], cap.getBackendName())
        print('Automatic test starts. Q or Ctrl+C to stop early.')
        for i, (name, _) in enumerate(POSES, 1):
            print(f'{i}. {name}: {PREP_SECONDS}s prepare + {TEST_SECONDS}s record')
        with (out/'pose_results.csv').open('w', newline='', encoding='utf-8-sig') as f:
            cw = csv.writer(f)
            cw.writerow(['frame','time_sec','pose','person_detected','track_id','fps','inference_ms','valid_keypoints','upper_body_valid','lower_body_valid','mean_confidence','bbox_width_height_ratio',*KEYPOINT_NAMES])
            start = prev = time.perf_counter()
            fps = 0.0
            frame_id = 0
            last_phase = None
            last_video = None
            next_video = 0
            while True:
                ok, frame = cap.read()
                captured = time.perf_counter()
                if not ok:
                    print('Camera read failed')
                    break
                elapsed = captured - start
                phase = phase_at(elapsed)
                if phase is None:
                    completed = True
                    break
                idx, recording, remaining = phase
                name, instruction = POSES[idx]
                if last_phase != (idx, recording):
                    print(f'[{idx+1}/{len(POSES)}] {name}: '+('RECORD' if recording else 'PREPARE'))
                    beep(recording)
                    last_phase = (idx, recording)
                    f.flush()
                result = model.track(frame, persist=True, tracker='bytetrack.yaml', device=device, imgsz=IMAGE_SIZE, verbose=False)[0]
                annotated = result.plot()
                frame_id += 1
                now = time.perf_counter()
                inst = 1/max(now-prev, 1e-6)
                fps = inst if frame_id == 1 else .9*fps+.1*inst
                prev = now
                detected = False
                track_id = -1
                conf = np.zeros(17, dtype=np.float32)
                ratio = 0.0
                if result.boxes is not None and len(result.boxes) and result.keypoints is not None and result.keypoints.conf is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    i = int(np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])))
                    conf = result.keypoints.conf[i].cpu().numpy()
                    detected = True
                    if result.boxes.id is not None:
                        track_id = int(result.boxes.id[i].item())
                    x1,y1,x2,y2 = boxes[i]
                    ratio = float((x2-x1)/max(y2-y1,1))
                valid = conf >= KEYPOINT_CONF
                count, upper, lower = int(valid.sum()), int(valid[:11].sum()), int(valid[11:].sum())
                mean = float(conf.mean())
                inference = float(result.speed.get('inference',0) or 0)
                if recording:
                    cw.writerow([frame_id,round(elapsed,4),name,int(detected),track_id,round(fps,2),round(inference,2),count,upper,lower,round(mean,4),round(ratio,4),*np.round(conf,4)])
                    stats[name].append((elapsed,int(detected),count,lower,mean,fps,inference,track_id))
                # Large countdown and action cue, readable at a distance.
                color = (0,220,0) if recording else (0,220,255)
                h,w = annotated.shape[:2]
                overlay = annotated.copy()
                cv2.rectangle(overlay,(0,0),(w,120),(0,0,0),-1)
                annotated = cv2.addWeighted(overlay,.7,annotated,.3,0)
                lines = [f'{idx+1}/{len(POSES)}  {name}  |  {"RECORD" if recording else "PREPARE"}: {math.ceil(remaining)}s', instruction,
                         f'FPS {fps:.1f} | ID {track_id} | Points {count}/17 | Lower {lower}/6 | YOLO {inference:.1f} ms']
                for j,line in enumerate(lines):
                    cv2.putText(annotated,line,(12,33+j*36),cv2.FONT_HERSHEY_SIMPLEX,.9 if j==0 else .65,color if j==0 else (255,255,255),2,cv2.LINE_AA)
                if SAVE_VIDEO:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out/'pose_test.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),VIDEO_FPS,(w,h))
                        if not writer.isOpened():
                            print('Video writer unavailable; continuing CSV test')
                            writer.release()
                            writer = False
                    if writer is not False:
                        # Resample annotated frames to a fixed video timeline.
                        # Fill elapsed slots with the previous frame, not a future frame.
                        if last_video is None:
                            last_video = annotated
                        target = int(elapsed*VIDEO_FPS)
                        while next_video < target:
                            writer.write(last_video)
                            next_video += 1
                        if next_video == target:
                            writer.write(annotated)
                            next_video += 1
                        last_video = annotated
                cv2.imshow('Automatic Full Body Pose Test',annotated)
                if cv2.waitKey(1)&0xFF in (ord('q'),ord('Q'),27):
                    break
                if cv2.getWindowProperty('Automatic Full Body Pose Test',cv2.WND_PROP_VISIBLE)<1:
                    break
    except KeyboardInterrupt:
        print('Stopped by user')
    finally:
        cap.release()
        if writer is not None and writer is not False:
            writer.release()
        cv2.destroyAllWindows()
        with (out/'pose_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
            cw = csv.writer(f)
            cw.writerow(['pose','frames','detection_rate_percent','avg_valid_keypoints','avg_lower_keypoints','avg_confidence','avg_fps','avg_inference_ms','unique_track_ids','recorded_span_sec'])
            for name,_ in POSES:
                rows = stats[name]
                if not rows:
                    cw.writerow([name,0,'','','','','','','',0])
                    continue
                a = np.asarray(rows)
                detected = a[:,1] == 1
                vals = [name,len(rows),round(a[:,1].mean()*100,2),round(a[:,2].mean(),2),round(a[:,3].mean(),2),round(a[detected,4].mean(),4) if detected.any() else 0,round(a[:,5].mean(),2),round(a[:,6].mean(),2),len(set(a[a[:,7]>=0,7])),round(a[-1,0]-a[0,0],2)]
                cw.writerow(vals)
                print(name, '| frames:',vals[1],'| detected:',vals[2],'% | keypoints:',vals[3],'/17 | lower:',vals[4],'/6')
        print('Completed all phases:', completed)
        print('Output:',out)


if __name__ == '__main__':
    main()
