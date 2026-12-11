"""Latest-only background JPEG publishing; no second camera."""
import threading,time,cv2
from monitor_ipc import atomic_bytes
class VideoPublisher:
    def __init__(self,out):
        self.path=out/"latest.jpg"; self.lock=threading.Lock()
        self.frame=None; self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def offer(self,frame):
        with self.lock: self.frame=frame.copy()
    def run(self):
        while not self.stop.wait(.1):
            with self.lock: frame,self.frame=self.frame,None
            if frame is None: continue
            try:
                h,w=frame.shape[:2]; width=min(w,640)
                img=cv2.resize(frame,(width,max(1,round(h*width/w))))
                ok,buf=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,75])
                if ok: atomic_bytes(self.path,buf.tobytes(),3)
            except Exception: pass
    def close(self):
        self.stop.set(); self.thread.join(timeout=1)
        try: self.path.unlink(missing_ok=True)
        except OSError: pass
