"""Independent AB v1 -> Arduino serial bridge. Run before or after AI."""
import argparse,json,time,os
from pathlib import Path
from monitor_ipc import atomic_json

def command(s,fresh):
    if s and s.get("alarm_active") is True: return "F"
    if not fresh or not s or not s.get("running"): return "U"
    return {"NORMAL":"N","SUSPECTED":"S","FALL":"F"}.get(s.get("ai_state"),"U")

def main():
    import serial
    ap=argparse.ArgumentParser()
    ap.add_argument("--port",default="COM4")
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent/"integrated_ab_outputs")
    ap.add_argument("--demo",action="store_true")
    ap.add_argument("--session",type=Path,help="Monitor only this run folder; otherwise newest run")
    a=ap.parse_args()
    with serial.Serial(a.port,115200,write_timeout=.2) as ser:
        time.sleep(2)
        def send(c): ser.write((c+"\n").encode("ascii"))
        if a.demo:
            for c in "NSUFANU":
                print(c,flush=True)
                for _ in range(12): send(c);time.sleep(.2)
            return
        a.root.mkdir(parents=True,exist_ok=True)
        pending=None; last_print=None
        # Never clear a latched event just because a new run starts or file goes stale.
        try:
            while True:
                stop=os.getenv("HOME_MONITOR_STOP_FILE")
                if stop and Path(stop).exists(): break
                s=None; fresh=False; session=None
                try:
                    paths=[a.session/"system_state.json"] if a.session else list(a.root.glob("*/system_state.json"))
                    if paths:
                        path=max(paths,key=lambda x:x.parent.name)
                        s=json.loads(path.read_text(encoding="utf-8"))
                        session=str(path.parent)
                        fresh=abs(time.time()-path.stat().st_mtime)<1.5
                except (OSError,ValueError): pass
                c=command(s,fresh)
                if c=="F":
                    pending=(session,s.get("event_id") if s else None)
                elif pending and c!="F":
                    # Confirm explicit acknowledgement in same session event log.
                    try:
                        records=[json.loads(x) for x in (Path(pending[0])/"events.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                        if any(r.get("event")=="ALARM_ACK" and r.get("event_id")==pending[1] for r in records):
                            send("A");pending=None
                    except (OSError,ValueError): pass
                send("F" if pending else c)
                atomic_json(a.root/"arduino_status.json",dict(updated_at=time.time(),port=a.port,command="F" if pending else c,session=Path(session).name if session else None,serial_write_ok=True))
                if (c,pending)!=last_print:
                    print("state:",c,"latched:",bool(pending),flush=True);last_print=(c,pending)
                time.sleep(.2)
        except KeyboardInterrupt:
            pass
        finally:
            try: send("F" if pending else "U")
            finally: atomic_json(a.root/"arduino_status.json",dict(updated_at=time.time(),serial_write_ok=False,port=a.port))
if __name__=="__main__": main()
