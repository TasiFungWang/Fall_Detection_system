"""因果多尺度 8/15/30 點，短窗口先啟用；缺失長窗口以 mask 表示。"""
from collections import deque
import numpy as np
from enhanced_features import raw_features,encode_window,DIM
LENGTHS=(8,15,30)
TOTAL=sum(LENGTHS)
VERSION='ms6_pose68_v1'
class MultiBuffer:
    def __init__(self):
        self.raw=deque(maxlen=30);self.next_t=None
        self.last_good=np.full(17,-np.inf);self.prev=np.zeros((17,3),np.float32)
        self.last=None
    def update(self,t,b,k):
        if self.last is not None and (t<self.last or t-self.last>.25):
            self.raw.clear();self.next_t=None;self.last_good[:]=-np.inf
        self.last=t
        p=np.asarray(k,np.float32).copy()
        if p.shape!=(17,3):return None
        p=np.nan_to_num(p,nan=0,posinf=0,neginf=0)
        good=p[:,2]>=.35
        self.prev[good]=p[good];self.last_good[good]=t
        fill=(~good)&(t-self.last_good<=.2)
        # 低 confidence 的因果短期補值，原始有效點從不修改。
        p[fill,:2]=self.prev[fill,:2];p[fill,2]=.35
        r=raw_features(b,p)
        if self.raw and t-self.raw[-1][0]>.25:self.raw.clear();self.next_t=None
        if r is None:return None
        if self.next_t is not None and t+1e-8<self.next_t:return None
        self.next_t=t+.1-1e-6
        self.raw.append((t,r))
        if len(self.raw)<LENGTHS[0]:return None
        x=np.zeros((TOTAL,DIM),np.float32);m=np.zeros(3,bool);offset=0
        for i,n in enumerate(LENGTHS):
            if len(self.raw)>=n:
                win=list(self.raw)[-n:]
                a=encode_window(win)
                # 前五點中位人體高度減少初始單幀 box 波動；保持幾何特徵定義。
                scale=max(float(np.median([r[2].height for _,r in win[:5]])),1)
                factor=max(win[0][1][2].height,1)/scale
                a[:,:51].reshape(n,17,3)[:,:,:2]*=factor
                a[:,[51,54,55,56,58,59,60,63,64,65]]*=factor
                a[:,:51].reshape(n,17,3)[:,:,:2]=np.clip(a[:,:51].reshape(n,17,3)[:,:,:2],-3,3)
                a[:,51:]=np.clip(a[:,51:],-10,10)
                x[offset:offset+n]=a;m[i]=True
            offset+=n
        return x,m
def cue(x,m):
    from cv5_alarm import motion_cue
    n=1 if m[1] else 0;start=sum(LENGTHS[:n]);return motion_cue(x[start:start+LENGTHS[n]])
