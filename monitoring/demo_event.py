"""Isolated demo only; never writes into real AI output directory."""
import time,json,uuid,os
from datetime import datetime
from pathlib import Path
from monitor_ipc import atomic_json,read_json
root=Path(__file__).resolve().parent/"demo_outputs"
out=root/datetime.now().strftime("%Y%m%d_%H%M%S_%f"); out.mkdir(parents=True)
eid=uuid.uuid4().hex; start=time.monotonic()
def state(kind,alarm,posture,running=True):
    data=dict(time_sec=round(time.monotonic()-start,3),running=running,ai_state=kind,score=.92 if kind=="FALL" else .05,effective_score=.8 if kind=="FALL" else .05,posture=posture,posture_confidence=.8,alarm_active=alarm,event_id=eid if alarm else None)
    if not atomic_json(out/"system_state.json",data): print("WARNING: state update skipped",flush=True)
def event(kind):
    with (out/"events.jsonl").open("a") as f: f.write(json.dumps(dict(event=kind,event_id=eid,time_sec=time.monotonic()-start,score=.92))+"\n")
def hold(kind,alarm,posture,seconds):
    print(kind,alarm,flush=True)
    for _ in range(seconds*5): state(kind,alarm,posture); time.sleep(.2)
(out/"events.jsonl").touch()
hold("NORMAL",False,"standing",4)
hold("SUSPECTED",False,"bending",3)
event("ALARM_OPEN"); hold("FALL",True,"lying",5)
print("Waiting for web ACK (60 seconds).",flush=True)
deadline=time.monotonic()+60
acked=False
while time.monotonic()<deadline:
    state("NORMAL",True,"standing")
    req=read_json(out/"ack_request.json")
    if req.get("session")==out.name and req.get("event_id")==eid and isinstance(req.get("created_at"),(float,int)) and 0<=time.time()-req["created_at"]<=15:
        event("ALARM_ACK");state("NORMAL",False,"standing")
        atomic_json(out/"ack_result.json",dict(request_id=req["request_id"],status="acknowledged",event_id=eid))
        acked=True;break
    time.sleep(.2)
if not acked:
    event("SESSION_END_PENDING");state("STOPPED",True,"UNKNOWN",False);raise SystemExit("No ACK; alarm remains pending.")
hold("NORMAL",False,"standing",4)
state("STOPPED",False,"UNKNOWN",False)
