"""v0.3 特徵：51 骨架值 + 17 動態/幾何值，訓練及推論共用。
骨架缺失以零座標及零 confidence 表示；不將缺失視為真實座標。
"""
from collections import deque
import numpy as np
from fall_detector import features
SEQ_LEN=15
SAMPLE_HZ=10
MAX_GAP=.25
DIM=68
VERSION='pose68_v1'

def raw_features(box,points):
    p=np.asarray(points,dtype=np.float32)
    b=np.asarray(box,dtype=np.float32)
    if p.shape!=(17,3) or b.shape!=(4,) or not np.isfinite(b).all(): return None
    p=np.nan_to_num(p,nan=0,posinf=0,neginf=0)
    f=features(b,p)
    if f is None: return None
    return b,p,f

def _angle(a,b,c):
    u=a-b;v=c-b
    den=np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.arccos(np.clip(np.dot(u,v)/max(float(den),1e-6),-1,1))/np.pi) if den>1e-6 else 0.

def encode_window(window):
    base=window[0][1][2]; scale=max(base.height,1)
    out=[];prev=None
    for t,(b,p,f) in window:
        xy=p[:,:2];mask=p[:,2]>=.35
        hip=(xy[11]+xy[12])/2; shoulder=(xy[5]+xy[6])/2
        norm=np.clip((xy-hip)/scale,-3,3)
        norm[~mask]=0
        conf=np.where(mask,np.clip(p[:,2],0,1),0)
        skeleton=np.column_stack((norm,conf)).ravel()
        center=(b[:2]+b[2:])/2
        if prev is None: bx,by,ang_vel,hy_vel,h_vel,acc=0.,0.,0.,0.,0.,0.
        else:
            pt,ph,pc,pa,pheight,pvel=prev;dt=max(t-pt,.001)
            bx,by=(center-pc)/scale/dt
            ang_vel=(f.angle-pa)/90/dt
            hy_vel=(f.hip_y-ph)/scale/dt
            h_vel=(f.height-pheight)/scale/dt
            acc=(hy_vel-pvel)/dt
        knee=[_angle(xy[a],xy[k],xy[c]) if mask[[a,k,c]].all() else 0. for a,k,c in [(11,13,15),(12,14,16)]]
        ankle=[xy[i,1] for i in (15,16) if mask[i]]
        head=(xy[0,1]-hip[1])/scale if mask[0] else 0.
        ankle_gap=(float(np.mean(ankle))-hip[1])/scale if ankle else 0.
        geom=[(f.hip_y-base.hip_y)/scale,f.angle/90,min(f.ratio,4)/4,f.height/scale,
              bx,by,ang_vel,hy_vel,h_vel,acc,knee[0],knee[1],head,ankle_gap,
              (shoulder[1]-hip[1])/scale,float(mask.mean()),float(conf.mean())]
        out.append(np.concatenate((skeleton,np.clip(geom,-10,10))).astype(np.float32))
        prev=t,f.hip_y,center,f.angle,f.height,hy_vel
    return np.asarray(out,np.float32)

class EnhancedBuffer:
    def __init__(self):
        self.window=deque(maxlen=SEQ_LEN);self.next_t=None
    def update(self,t,raw):
        if self.window and (t<self.window[-1][0] or t-self.window[-1][0]>MAX_GAP):
            self.window.clear();self.next_t=None
        if raw is None:return None
        if self.next_t is not None and t+1e-8<self.next_t:return None
        self.next_t=t+1/SAMPLE_HZ-1e-6
        self.window.append((t,raw))
        return encode_window(self.window) if len(self.window)==SEQ_LEN else None
