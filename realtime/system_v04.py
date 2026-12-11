"""Pure Python event management, scheduling and optional conservative target selection."""
import math, uuid, json
from pathlib import Path

class Scheduler:
    def __init__(self, hz=10, mode="legacy"):
        self.period=1/hz
        self.mode=mode
        self.next=0.
        self.skipped=0
    def due(self,t):
        if t+1e-8<self.next:
            return False
        if self.mode=="legacy":
            self.next=t+self.period-1e-6
        else:
            n=max(1,math.floor((t-self.next+1e-8)/self.period)+1)
            self.skipped+=n-1
            self.next+=n*self.period
        return True

class EventManager:
    """Alarm is independent of current AI state. Only explicit acknowledgement clears it."""
    def __init__(self,emit):
        self.emit=emit
        self.id=None
        self.count=0
        self.triggers=0
    def update(self,t,state,trigger,track_id=None,score=None):
        if trigger:
            self.triggers+=1
            if self.id is None:
                self.id=uuid.uuid4().hex
                self.count+=1
                kind="ALARM_OPEN"
            else:
                kind="ALARM_REPEAT"
            self.emit(dict(time_sec=t,event=kind,event_id=self.id,trigger_id=uuid.uuid4().hex,track_id=track_id,score=score,state=state))
    def acknowledge(self,t):
        if self.id is not None:
            self.emit(dict(time_sec=t,event="ALARM_ACK",event_id=self.id))
            self.id=None
    def finish(self,t):
        if self.id is not None:
            self.emit(dict(time_sec=t,event="SESSION_END_PENDING",event_id=self.id))
    def snapshot(self):
        return dict(alarm_active=self.id is not None,event_id=self.id,incident_count=self.count,raw_triggers=self.triggers)

class TargetSelector:
    """Optional experiment: preserve current ID; after loss, prefer overlapping/nearby candidate.
    Never transfer temporal history between IDs. Ambiguous matches stay UNKNOWN briefly.
    After timeout, acquire a unique foreground candidate; no identity guarantee.
    """
    def __init__(self,roi=None):
        self.roi=roi
        self.id=None
        self.box=None
        self.seen=None
    @staticmethod
    def area(b):
        return max(0,b[2]-b[0])*max(0,b[3]-b[1])
    @staticmethod
    def center(b):
        return ((b[0]+b[2])/2,(b[1]+b[3])/2)
    def select(self,t,tracks,shape):
        h,w=shape[:2]
        def inside(r):
            x,y=self.center(r[1])
            return self.roi is None or (self.roi[0]<=x/w<=self.roi[2] and self.roi[1]<=y/h<=self.roi[3])
        candidates=[r for r in tracks if inside(r) and self.area(r[1])>0]
        same=next((r for r in candidates if r[0]==self.id),None)
        if same is not None:
            self.box=same[1]; self.seen=t
            return [same],False
        gap=float("inf") if self.seen is None else t-self.seen
        if gap<.5:
            return [],False
        chosen=None
        if self.box is not None and gap<=1.5:
            cx,cy=self.center(self.box)
            scale=max(1.,math.sqrt(self.area(self.box)))
            ranked=sorted((math.hypot(self.center(r[1])[0]-cx,self.center(r[1])[1]-cy)/scale,i,r) for i,r in enumerate(candidates))
            if ranked and ranked[0][0]<=1.0 and (len(ranked)==1 or ranked[1][0]-ranked[0][0]>=.3):
                chosen=ranked[0][2]
        else:
            ranked=sorted(candidates,key=lambda r:self.area(r[1]),reverse=True)
            if ranked and (len(ranked)==1 or self.area(ranked[0][1])>=1.5*self.area(ranked[1][1])):
                chosen=ranked[0]
        if chosen is None:
            return [],False
        changed=chosen[0]!=self.id
        self.id,self.box,self.seen=chosen[0],chosen[1],t
        return [chosen],changed

def atomic_json(path,data):
    """Publish a complete snapshot; transient Windows file locks must not stop AI."""
    import time
    path=Path(path)
    tmp=path.with_name(f"{path.stem}_{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
        for attempt in range(3):
            try:
                tmp.replace(path)
                return True
            except PermissionError:
                if attempt<2:
                    time.sleep(.005)
        print(f"[WARNING] JSON update skipped: {path}",flush=True)
        return False
    except OSError as e:
        print(f"[WARNING] JSON update failed: {e}",flush=True)
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
