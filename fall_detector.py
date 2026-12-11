"""純 Python 時序判斷：每人獨立狀態，時間單位秒，位置以初始人體高度正規化。"""
from dataclasses import dataclass
from math import atan2, degrees, hypot
from collections import deque

@dataclass
class Features:
    hip_y: float
    angle: float
    ratio: float
    height: float

def features(box, points, conf=0.35):
    """COCO 17 點：(x,y,confidence)，缺少可靠肩髖點則不判斷。"""
    if len(points)<17 or any(points[i][2]<conf for i in (5,6,11,12)):
        return None
    sx,sy=[sum(points[i][j] for i in (5,6))/2 for j in (0,1)]
    hx,hy=[sum(points[i][j] for i in (11,12))/2 for j in (0,1)]
    if hypot(hx-sx,hy-sy)<5: return None
    x1,y1,x2,y2=box
    h=max(y2-y1,1)
    return Features(hy,degrees(atan2(abs(hx-sx),abs(hy-sy))),max(x2-x1,0)/h,h)

class FallDetector:
    """以秒數而非固定幀數判斷，快速下降後倒地才觸發。
    這是待校準的研究基準，不是醫療級分類器。"""
    def __init__(self, drop=0.25, angle=55, ratio=0.95, confirm=1.0, recovery=1.5):
        self.drop,self.angle,self.ratio=drop,angle,ratio
        self.confirm,self.recovery=confirm,recovery
        self.history=deque()
        self.state='NORMAL'
        self.pending=None
        self.low_since=None
        self.up_since=None
        self.last=None

    def update(self,t,f):
        if self.last is not None and (t<self.last or t-self.last>0.7):
            self.history.clear()
            self.pending=self.low_since=self.up_since=None
            if self.state!='FALL': self.state='NORMAL'
        self.last=t
        if f is None:
            self.history.clear()
            self.pending=self.low_since=self.up_since=None
            if self.state!='FALL': self.state='NORMAL'
            return self.state,False
        while self.history and t-self.history[0][0]>1.0: self.history.popleft()
        horizontal=f.angle>=self.angle and f.ratio>=self.ratio
        upright=f.angle<35 and f.ratio<0.85
        rapid=any(0.12<=t-old_t<=1 and old.angle<45 and
                  (f.hip_y-old.hip_y)/old.height>=self.drop for old_t,old in self.history)
        self.history.append((t,f))
        event=False
        if self.state=='FALL':
            self.up_since=(self.up_since if self.up_since is not None else t) if upright else None
            if self.up_since is not None and t-self.up_since>=self.recovery:
                self.state='NORMAL'; self.pending=self.low_since=self.up_since=None
        else:
            if rapid and self.pending is None: self.pending=t
            if self.pending is not None:
                self.state='SUSPECTED'
                self.low_since=(self.low_since if self.low_since is not None else t) if horizontal else None
                if self.low_since is not None and t-self.low_since>=self.confirm:
                    self.state='FALL';event=True
                elif t-self.pending>3:
                    self.state='NORMAL';self.pending=self.low_since=None
        return self.state,event
