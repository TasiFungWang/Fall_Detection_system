"""YOLO 只負責人體與骨架，內建 ByteTrack 負責 ID。"""
class PoseModel:
    def __init__(self,weights='yolo11n-pose.pt',device=None):
        from ultralytics import YOLO
        self.model=YOLO(weights)
        self.device=device
    def track(self,frame):
        kwargs={'persist':True,'tracker':'bytetrack.yaml','verbose':False,'conf':0.35}
        if self.device is not None: kwargs['device']=self.device
        r=self.model.track(frame,**kwargs)[0]
        if r.boxes is None or r.boxes.id is None or r.keypoints is None: return []
        return [(int(i),b,k) for i,b,k in zip(r.boxes.id.cpu().tolist(),r.boxes.xyxy.cpu().tolist(),r.keypoints.data.cpu().tolist())]
