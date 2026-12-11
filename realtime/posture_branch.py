"""Independent B2 posture branch; never controls fall alarms."""
import time
from collections import deque
import numpy as np
from posture_features import VERSION, Window

class PostureBranch:
    def __init__(self, bundle, threshold=.35, motion=True):
        if bundle["version"] != VERSION:
            raise ValueError("Incompatible B2 feature version")
        self.model = bundle["model"]
        self.classes = list(self.model.classes_)
        if set(self.classes) != {"standing","walking","sitting","bending","squatting","lying"}:
            raise ValueError("Expected six-class B2 model")
        if getattr(self.model,"n_features_in_",190)!=190:
            raise ValueError("Expected 190 features")
        # Avoid launching hundreds of parallel tree tasks on each frame.
        if hasattr(self.model,"n_jobs"):
            self.model.n_jobs=1
        self.threshold=threshold
        self.motion=motion
        self.win=Window()
        self.history=deque(maxlen=3)
        self.identity=None
        self.last=None

    def reset(self):
        self.win.reset()
        self.history.clear()
        self.identity=None
        self.last=None

    def step(self,t,tracks,active):
        start=time.perf_counter()
        result=dict(posture="UNKNOWN",posture_raw="UNKNOWN",posture_confidence=None,
                    posture_reason="NO_TARGET",posture_track_id=None,
                    posture_probabilities={},posture_motion=None,posture_ms=0.)
        try:
            target=next((r for r in tracks if active is not None and r[0]==active),None)
            if target is None:
                self.reset()
                return result
            identity,box,k=target
            result["posture_track_id"]=int(identity)
            if self.identity!=identity or (self.last is not None and t-self.last>.35):
                self.reset()
            self.identity=identity
            self.last=t
            x=self.win.step(t,k,box,identity)
            if x is None:
                self.history.clear()
                result["posture_reason"]="WARMUP_OR_QUALITY"
                return result
            pr=np.asarray(self.model.predict_proba(x[None])[0],dtype=float)
            if not np.isfinite(pr).all():
                raise ValueError("Nonfinite posture probabilities")
            self.history.append(pr)
            avg=np.mean(self.history,axis=0)
            raw=self.classes[int(pr.argmax())]
            label=self.classes[int(avg.argmax())]
            conf=float(avg.max())
            result.update(posture_raw=str(raw),posture_confidence=conf,
                          posture_probabilities={str(c):float(v) for c,v in zip(self.classes,avg)},
                          posture_reason="LOW_CONFIDENCE")
            if conf>=self.threshold:
                result.update(posture=str(label),posture_reason="MODEL")
            # Robust net displacement and relative leg variation over the causal window.
            # Never infer standing solely from lack of horizontal translation.
            rows=list(self.win.buf)
            hips=np.array([r[3] for r in rows])
            scale=max(1.,float(np.median([r[4] for r in rows])))
            n=max(1,len(rows)//3)
            displacement=float(np.linalg.norm(np.median(hips[-n:],axis=0)-np.median(hips[:n],axis=0))/scale)
            # Normalized joint coordinates at indices 22..33 (hips, knees, ankles).
            arr=np.array([r[1] for r in rows])
            lower_ok=bool(np.all(arr[:,51+10] >= .83))
            leg_variation=float(np.median(np.std(arr[:,26:34],axis=0))) if lower_ok else None
            result["posture_motion"]=dict(displacement=displacement,leg_variation=leg_variation)
            if self.motion and result["posture"]=="walking" and lower_ok and displacement<.12 and leg_variation<.045:
                stand=float(avg[self.classes.index("standing")])
                # Require plausible competing model evidence; otherwise abstain.
                if stand>=self.threshold and conf-stand<=.15:
                    result.update(posture="standing",posture_confidence=stand,posture_reason="STATIONARY_SUPPORT")
                else:
                    result.update(posture="UNKNOWN",posture_reason="WALKING_UNVERIFIED")
            return result
        except Exception as e:
            self.reset()
            result.update(posture="UNKNOWN",posture_reason="B_ERROR",posture_error=str(e))
            return result
        finally:
            result["posture_ms"]=round((time.perf_counter()-start)*1000,3)
