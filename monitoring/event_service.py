"""Read immutable event IDs from AB logs; never modify AI or hardware state."""
import os,json,time,uuid,threading
from pathlib import Path
from datetime import datetime,timedelta
from collections import deque
from database import connect,init
import line_bot
def now(): return datetime.now().astimezone().isoformat(timespec="seconds")
def read_json(path):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError): return {}
def event_time(session,t):
    try:
        # Folder timestamp precedes preparation; exact wall-clock origin is not logged.
        dt=datetime.strptime(session,"%Y%m%d_%H%M%S_%f")+timedelta(seconds=float(t))
        return dt.astimezone().isoformat(timespec="seconds")
    except (ValueError,TypeError): return now()
class Monitor:
    def __init__(self,root,db,demo=False):
        self.root=Path(root); self.db=Path(db); self.demo=demo
        init(db); self.started=time.time(); self.lock=threading.Lock()
        self.state={}; self.history=deque(maxlen=150); self.last=None; self.last_record=0
        self.offsets={}; self.sessions=set(); self.stop=threading.Event(); self.error=""
        self.last_status=None
    def enqueue(self,c,eid,kind,message,allow):
        status="pending" if allow and line_bot.enabled() and line_bot.configured() else "disabled"
        c.execute("INSERT OR IGNORE INTO notifications(event_id,kind,retry_key,message,status) VALUES(?,?,?,?,?)",(eid,kind,str(uuid.uuid4()),message,status))
    def ingest(self,session,e,allow=False,state=None):
        eid=e.get("event_id"); kind=e.get("event"); state=state or {}
        if not eid: return
        test=int(self.demo)
        with connect(self.db) as c:
            if kind=="ALARM_OPEN":
                stamp=now() if allow else event_time(session,e.get("time_sec",0))
                posture=state.get("posture") if state.get("event_id")==eid and abs(float(state.get("time_sec",0))-float(e.get("time_sec",0)))<=1 else None
                c.execute("INSERT OR IGNORE INTO fall_events VALUES(?,?,?,?,?,?,?,?)",(eid,session,stamp,e.get("score"),posture,"OPEN",None,test))
                if c.execute("SELECT changes()").fetchone()[0]:
                    msg=f"{'【測試】' if test else '🚨'} 跌倒警報\n偵測時間（監控端）：{stamp}\n姿態：{posture or '未知'}\n請立即確認使用者安全。"
                    url=os.getenv("MONITOR_PUBLIC_URL","").strip()
                    if url.startswith(("http://","https://")): msg+="\\n監控網頁："+url
                    self.enqueue(c,eid,"open",msg,allow)
            elif kind=="ALARM_ACK":
                stamp=now() if allow else event_time(session,e.get("time_sec",0))
                c.execute("UPDATE fall_events SET status='ACK',acknowledged_at=? WHERE event_id=? AND status!='ACK'",(stamp,eid))
                if c.execute("SELECT changes()").fetchone()[0] and os.getenv("LINE_NOTIFY_ON_ACK","false").lower()=="true":
                    self.enqueue(c,eid,"ack",f"{'【測試】' if test else ''} 跌倒警報已人工解除。\n事件：{eid[:8]}\n解除不代表已確認醫療安全。",allow)
            elif kind=="SESSION_END_PENDING":
                c.execute("UPDATE fall_events SET status='PENDING_STOP' WHERE event_id=? AND status='OPEN'",(eid,))
    def tick(self):
        paths=sorted(self.root.glob("*/events.jsonl"))
        states=sorted(self.root.glob("*/system_state.json"))
        latest=states[-1] if states else None
        state=read_json(latest) if latest else {}
        age=max(0,time.time()-latest.stat().st_mtime) if latest else None
        live=bool(state.get("running") and age is not None and age<3)
        for path in paths:
            session=path.parent.name
            fresh=path.stat().st_mtime>=self.started-1
            first=path not in self.offsets
            pos=self.offsets.get(path,0)
            with path.open("rb") as f:
                f.seek(pos)
                while True:
                    line=f.readline()
                    if not line or not line.endswith(b"\n"): break
                    pos=f.tell()
                    try: e=json.loads(line)
                    except ValueError: continue
                    # Historical imports do not send messages; a currently active event
                    # is eligible only when first observed in a live session.
                    allow=bool(latest and path.parent==latest.parent and (not first or (live and state.get("event_id")==e.get("event_id") and state.get("alarm_active"))))
                    self.ingest(session,e,allow,state)
            self.offsets[path]=pos
        snapshot=dict(state,online=live,age_sec=age,session=latest.parent.name if latest else None,
                      arduino="UNVERIFIED",line="configured" if line_bot.enabled() and line_bot.configured() else "disabled",demo=self.demo)
        hw=read_json(self.root/"arduino_status.json")
        if not self.demo and hw.get("serial_write_ok") and time.time()-hw.get("updated_at",0)<2 and hw.get("session")==snapshot["session"]:
            snapshot["arduino"]="SERIAL_WRITE_OK"
            snapshot["arduino_command"]=hw.get("command")
        if latest:
            try: snapshot["video_available"]=live and time.time()-(latest.parent/"latest.jpg").stat().st_mtime<2
            except OSError: snapshot["video_available"]=False
        if not live: snapshot["display_state"]="OFFLINE"
        else: snapshot["display_state"]="FALL" if state.get("alarm_active") else state.get("ai_state","UNKNOWN")
        identity=(snapshot["session"],state.get("time_sec"))
        with self.lock:
            self.state=snapshot
            if live and identity!=self.last:
                if self.last and self.last[0]!=identity[0]: self.history.clear()
                self.history.append({"t":state.get("time_sec"),"score":state.get("score"),"effective":state.get("effective_score")})
                self.last=identity
        if live and time.monotonic()-self.last_record>=1:
            self.last_record=time.monotonic()
            with connect(self.db) as c:
                c.execute("INSERT OR IGNORE INTO posture_history(recorded_at,session,time_sec,posture,confidence,ai_state,score,effective_score) VALUES(?,?,?,?,?,?,?,?)",
                  (now(),snapshot["session"],state.get("time_sec"),state.get("posture"),state.get("posture_confidence"),state.get("ai_state"),state.get("score"),state.get("effective_score")))
        health=(snapshot["session"],live)
        if health!=self.last_status:
            with connect(self.db) as c: c.execute("INSERT INTO system_logs(recorded_at,component,level,message) VALUES(?,?,?,?)",(now(),"AI","INFO",str(health)))
            self.last_status=health
    def send_one(self):
        with connect(self.db) as c:
            row=c.execute("SELECT * FROM notifications WHERE status IN ('pending','retry') AND next_at<=? ORDER BY id LIMIT 1",(time.time(),)).fetchone()
        if not row: return
        status,error=line_bot.push(row["message"],row["retry_key"])
        attempts=row["attempts"]+1
        if status=="retry" and attempts>=3: status="failed"
        with connect(self.db) as c:
            c.execute("UPDATE notifications SET status=?,attempts=?,next_at=?,error=? WHERE id=?",(status,attempts,time.time()+5*attempts,error,row["id"]))
    def loop(self):
        while not self.stop.is_set():
            try: self.tick(); self.error=""
            except Exception as e: self.error=type(e).__name__; print("Monitor:",self.error,flush=True)
            self.stop.wait(.2)
    def notify_loop(self):
        while not self.stop.is_set():
            try: self.send_one()
            except Exception as e: print("Notification:",type(e).__name__,flush=True)
            self.stop.wait(.5)
    def start(self):
        for fn in (self.loop,self.notify_loop): threading.Thread(target=fn,daemon=True).start()
