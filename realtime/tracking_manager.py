"""Conservative single-target association; ROI is acquisition-only (normalized xyxy)."""
import numpy as np

def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def center(b):
    return (np.asarray(b[:2])+np.asarray(b[2:]))/2
def iou(a,b):
    c=[max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
    x=area(c)
    return x/max(area(a)+area(b)-x,1)
def quality(k):
    k=np.asarray(k)
    return int((k[:,2]>=.5).sum()) if k.shape==(17,3) else 0

class TargetManager:
    def __init__(self,roi=None):
        self.roi=roi
        self.active=None
        self.box=None
        self.seen=None
    def select(self,t,tracks,shape):
        h,w=shape[:2]
        tracks=[r for r in tracks if area(r[1])>0 and np.asarray(r[2]).shape==(17,3)]
        if self.active is None:
            if self.roi:
                x1,y1,x2,y2=self.roi
                tracks=[r for r in tracks if x1<=center(r[1])[0]/w<=x2 and y1<=center(r[1])[1]/h<=y2]
            if not tracks:return [],False
            r=max(tracks,key=lambda r:area(r[1])*(.4+.6*quality(r[2])/17))
            self.active,self.box,self.seen=r[0],r[1],t
            return [r],True
        # Never switch to a distant background person merely because target disappears.
        same=[r for r in tracks if r[0]==self.active]
        if same:
            r=same[0]
            # Extreme discontinuity is treated as missing, not as motion.
            d=np.linalg.norm(center(r[1])-center(self.box))/max(np.hypot(self.box[2]-self.box[0],self.box[3]-self.box[1]),1)
            if d<=.9 or iou(r[1],self.box)>.1:
                self.box,self.seen=r[1],t
                return [r],False
        # Conservative short-gap re-association; reset feature buffers on new ID.
        candidates=[r for r in tracks if r[0]!=self.active and quality(r[2])>=6 and iou(r[1],self.box)>=.35]
        if t-self.seen<=1.2 and len(candidates)==1:
            r=candidates[0]
            self.active,self.box,self.seen=r[0],r[1],t
            return [r],True
        return [],False
