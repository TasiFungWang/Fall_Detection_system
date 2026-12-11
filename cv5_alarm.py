"""時序平滑、滯後恢復、快慢雙路確認。幾何只提供有限輔助，不阻擋慢速跌倒。"""
import math
import numpy as np
def motion_cue(w):
    # 52: torso angle/90, 51: relative hip displacement, 58: hip velocity
    # 相對髖部向下移動 + 姿態轉變，而非固定速度門檻。
    angle=float(w[-1,52]-w[0,52])
    down=float(w[-1,51]-w[0,51])
    return float(np.clip(max(0,angle)*max(0,down)*4,0,1))

class AdaptiveAlarm:
    def __init__(self,threshold=.55,confirm_s=.4,tau=.12,fast_margin=.2,bonus=.05,recover_s=1.):
        self.threshold=threshold;self.confirm_s=confirm_s;self.tau=tau
        self.fast_margin=fast_margin;self.bonus=bonus;self.recover_s=recover_s
        self.state='NORMAL';self.last=None;self.ema=None
        self.high=self.fast=self.low=None
    def update(self,t,p,cue=0.):
        dt=None if self.last is None else t-self.last
        if dt is None or dt<0 or dt>.25:
            self.high=self.fast=self.low=None;self.ema=None
        self.last=t
        p=max(0.,min(1.,float(p)))
        self.ema=p if self.ema is None or self.tau<=0 else math.exp(-max(dt,0)/self.tau)*self.ema+(1-math.exp(-max(dt,0)/self.tau))*p
        # 幾何只在分數接近門檻時微幅加分。
        s=min(1.,self.ema+self.bonus*max(0.,min(1.,float(cue)))) if self.ema>=self.threshold-.1 else self.ema
        if s>=self.threshold:
            self.high=t if self.high is None else self.high
            self.fast=(t if self.fast is None else self.fast) if s>=min(.99,self.threshold+self.fast_margin) else None
            self.low=None
            if self.state!='FALL':
                self.state='SUSPECTED'
                if t-self.high+1e-8>=self.confirm_s or (self.fast is not None and t-self.fast+1e-8>=min(.2,self.confirm_s)):
                    self.state='FALL';return self.state,True
        else:
            self.high=self.fast=None
            if self.state=='FALL':
                if s<max(0,self.threshold-.1):
                    self.low=t if self.low is None else self.low
                    if t-self.low+1e-8>=self.recover_s:self.state='NORMAL'
                else:self.low=None
            else:self.state='NORMAL'
        return self.state,False

def alarm_times(t,p,cues,params):
    a=AdaptiveAlarm(**params)
    return [float(x) for x,y,c in zip(t,p,cues) if a.update(float(x),float(y),float(c))[1]]
