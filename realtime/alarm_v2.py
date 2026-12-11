"""Experimental alarm variants; no checkpoint changes.
Motion evidence is a soft adjustment, never a speed-based hard rejection.
"""
from collections import deque
import math
import numpy as np
from realtime_joint9 import Session
from tracking_manager import TargetManager

class AlarmV2:
    def __init__(self,variant,threshold=.3,confirm=.2):
        self.variant=variant; self.threshold=threshold; self.confirm=confirm
        self.latched=False; self.reset_evidence()
    def reset_evidence(self):
        self.last=None; self.ema=None; self.high=None; self.fast=None
        self.low=None; self.state='NORMAL'
    def update(self,t,p,ready,adjust=0.):
        if not ready or p is None or not math.isfinite(p):
            self.reset_evidence()
            return 'UNKNOWN',False,None
        dt=t-self.last if self.last is not None else 0.
        if self.last is None or dt<=0 or dt>.25:
            self.reset_evidence();dt=0.
        self.last=t
        a=math.exp(-dt/.15) if self.ema is not None else 0.
        self.ema=p if self.ema is None else a*self.ema+(1-a)*p
        s=float(np.clip(self.ema+adjust,0,1))
        if s>=self.threshold:
            self.high=t if self.high is None else self.high
            self.low=None
            if s>=max(.65,self.threshold+.25):
                self.fast=t if self.fast is None else self.fast
            else:self.fast=None
            if self.state!='FALL':
                self.state='SUSPECTED'
                duration=.45 if self.variant=='D' else self.confirm
                fast=self.variant=='D' and self.fast is not None and t-self.fast>=.10-1e-8
                if t-self.high>=duration-1e-8 or fast:
                    self.state='FALL';self.latched=True
                    return self.state,True,s
        else:
            self.high=self.fast=None
            if self.state=='FALL':
                if s<max(0,self.threshold-.1):
                    self.low=t if self.low is None else self.low
                    if t-self.low>=1.:self.state='NORMAL'
                else:self.low=None
            else:self.state='NORMAL'
        return self.state,False,s

class MotionEvidence:
    def __init__(self):
        self.h=deque()
    def update(self,t,track):
        if track is None:
            self.h.clear();return 0.,None,None,None
        _,b,k=track
        k=np.asarray(k,float)
        hips=[k[i,:2] for i in (11,12) if k[i,2]>=.5]
        shoulders=[k[i,:2] for i in (5,6) if k[i,2]>=.5]
        if not hips or not shoulders:
            self.h.clear();return 0.,None,None,None
        hip=np.mean(hips,axis=0); shoulder=np.mean(shoulders,axis=0)
        d=hip-shoulder
        angle=math.degrees(math.atan2(abs(d[0]),abs(d[1])+1e-6))
        if self.h and t-self.h[-1][0]>.25:self.h.clear()
        self.h.append((t,float(hip[1]),angle,max(1.,float(b[3]-b[1]))))
        while self.h and t-self.h[0][0]>.8:self.h.popleft()
        if len(self.h)<4 or t-self.h[0][0]<.35:return 0.,None,None,angle
        scale=max(float(np.median([r[3] for r in self.h])),1)
        elapsed=t-self.h[0][0]
        dy=(hip[1]-self.h[0][1])/scale/elapsed
        da=angle-self.h[0][2]
        # Recovery: upward movement combined with torso becoming more upright.
        # Controlled descent: only a small penalty; slow falls remain possible.
        adjust=0.
        if dy<-.12 and da<-12:adjust=-.12
        elif dy>.05 and dy<.35 and abs(da)<15:adjust=-.07
        elif dy>.35 and da>15:adjust=.04
        return adjust,float(dy),float(da),float(angle)

class ImprovedSession:
    def __init__(self,net,params,device,variant,roi=None):
        self.core=Session(net,params,device)
        self.variant=variant
        self.target=TargetManager(roi) if variant in 'BCD' else None
        self.alarm=AlarmV2(variant,float(params.get('threshold',.3)),float(params.get('confirm_s',.2)))
        self.motion=MotionEvidence()
        self.previous_id=None
        self.previous_time=None
        self.missing=False
    @property
    def active(self):return self.core.active
    def step(self,t,frame,tracks):
        changed=False
        if self.target is not None:
            tracks,changed=self.target.select(t,tracks,frame.shape)
            if changed:
                self.core.reset()
                self.core.active=tracks[0][0]
        if self.previous_time is not None and t-self.previous_time>.25:
            self.core.clear_segment(); self.motion=MotionEvidence();self.alarm.reset_evidence()
        self.previous_time=t
        # Missing target must never feed stale motion into a new segment.
        if self.target is not None and tracks and self.missing:
            self.core.clear_segment();self.motion=MotionEvidence()
        score,_,_,valid,m,q=self.core.step(t,frame,tracks)
        track=next((r for r in tracks if r[0]==self.core.active),None)
        self.missing=track is None
        if changed or self.previous_id!=self.core.active:
            self.motion=MotionEvidence();self.alarm.reset_evidence()
        self.previous_id=self.core.active
        adjust,dy,da,angle=self.motion.update(t,track)
        ready=bool(m[0]) and track is not None and score is not None
        if self.target is not None:ready=ready and valid>=6
        if self.variant not in 'CD':adjust=0.
        state,event,effective=self.alarm.update(t,score,ready,adjust)
        return dict(score=score,state=state,new_alarm=int(event),valid_keypoints=valid,
                    short=int(m[0]),medium=int(m[1]),long=int(m[2]),motion_valid=int(q),
                    track_id=self.active,ready=int(ready),effective_score=effective,
                    motion_adjust=adjust,hip_velocity=dy,angle_change=da,torso_angle=angle,
                    latched=int(self.alarm.latched),target_changed=int(changed))
