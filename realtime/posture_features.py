"""Causal features shared by training and realtime. COCO 17 x (x,y,confidence)."""
import numpy as np
from collections import deque
LABELS = ("standing","walking","sitting","bending","squatting","kneeling","supine_lying","side_lying","prone_lying")
VERSION = "posture_b1_1"
def features(k, box):
    k=np.asarray(k,dtype=float); box=np.asarray(box,dtype=float)
    if k.shape!=(17,3) or not np.isfinite(k).all(): return None
    good=k[:,2]>=.5
    if good.sum()<9 or not (good[[5,6]].any() and good[[11,12]].any()): return None
    xy=k[:,:2]; h=max(1.,box[3]-box[1]); w=max(1.,box[2]-box[0])
    def center(ids):
        ids=[i for i in ids if good[i]]
        return xy[ids].mean(0)
    hip=center([11,12]); shoulder=center([5,6])
    scale=max(np.linalg.norm(hip-shoulder), .15*max(w,h),1.)
    norm=(xy-hip)/scale; norm[~good]=0
    def angle(a,b,c):
        if not good[[a,b,c]].all(): return -1.
        u=xy[a]-xy[b]; v=xy[c]-xy[b]
        return np.arccos(np.clip(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6),-1,1))/np.pi
    torso=hip-shoulder
    geom=[w/h,abs(torso[0])/max(np.linalg.norm(torso),1),torso[1]/max(np.linalg.norm(torso),1),
          *[angle(*q) for q in [(5,11,13),(6,12,14),(11,13,15),(12,14,16),(5,7,9),(6,8,10)]],
          good.mean(),good[11:].mean()]
    return np.r_[norm.ravel(),k[:,2],geom].astype(np.float32),hip/scale,hip,scale

class Window:
    def __init__(self): self.reset()
    def reset(self): self.buf=deque(); self.last=None; self.identity=None
    def step(self,t,k,box,identity):
        if self.identity!=identity or (self.last is not None and t-self.last>.35): self.reset()
        self.identity=identity
        if k is None:
            self.reset(); return None
        f=features(k,box)
        if f is None: self.reset(); return None
        self.last=t
        self.buf.append((t,*f))
        while self.buf and t-self.buf[0][0]>1.2: self.buf.popleft()
        if len(self.buf)<6 or t-self.buf[0][0]<.7: return None
        a=np.asarray([r[1] for r in self.buf])
        hips=np.asarray([r[3] for r in self.buf]); scales=np.asarray([r[4] for r in self.buf])
        dt=np.diff([r[0] for r in self.buf]); vel=np.diff(hips,axis=0)/np.maximum(dt[:,None],.001)/max(np.median(scales),1)
        return np.r_[a[-1],a.mean(0),a.std(0),np.abs(vel).mean(0),np.abs(vel).max(0)].astype(np.float32)

def select(result, active=None):
    if result.boxes is None or result.keypoints is None or result.boxes.id is None: return None
    ids=result.boxes.id.cpu().numpy().astype(int)
    boxes=result.boxes.xyxy.cpu().numpy(); kp=result.keypoints.data.cpu().numpy()
    if not len(ids): return None
    if active is not None:
        match=np.flatnonzero(ids==active)
        if not len(match): return None
        i=match[0]
    else: i=np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))
    return int(ids[i]),boxes[i],kp[i]
