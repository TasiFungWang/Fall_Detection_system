"""Small file-based IPC helpers. Never modify AI state from the web process."""
import json, os, time, uuid
from pathlib import Path
def atomic_bytes(path, data, attempts=10):
    path=Path(path); tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        tmp.write_bytes(data)
        for i in range(attempts):
            try:
                os.replace(tmp,path); return True
            except PermissionError:
                if i+1<attempts: time.sleep(.02)
        return False
    except OSError:
        return False
    finally:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
def atomic_json(path,data):
    return atomic_bytes(path,json.dumps(data,ensure_ascii=False).encode("utf-8"))
def read_json(path):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError,ValueError): return {}
def consume_ack(out, manager, state, t, publish):
    """Only the AI owner can acknowledge. Request scoped to session and event."""
    path=out/"ack_request.json"
    req=read_json(path)
    if not req: return
    rid=req.get("request_id")
    if not isinstance(rid,str) or not rid: return
    prev=read_json(out/"ack_result.json")
    if prev.get("request_id")==rid: return
    if req.get("session")!=out.name or req.get("event_id")!=manager.id or not manager.id:
        result="event_changed"
    elif not isinstance(req.get("created_at"),(int,float)) or not 0<=time.time()-req["created_at"]<=15:
        result="expired"
    elif state=="FALL": result="blocked_fall"
    else:
        manager.acknowledge(t); publish(t); result="acknowledged"
    atomic_json(out/"ack_result.json",dict(request_id=rid,status=result,event_id=req.get("event_id")))
