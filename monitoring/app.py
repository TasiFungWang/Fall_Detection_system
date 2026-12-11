import argparse, os, hmac, csv, io, re, time, uuid, secrets, threading
from monitor_ipc import atomic_json, read_json
from pathlib import Path
from flask import Flask, jsonify, render_template, Response, request
from event_service import Monitor
from database import connect
BASE=Path(__file__).resolve().parent
def create_app(m,password=""):
    app=Flask(__name__)
    csrf=secrets.token_urlsafe(32)
    ack_lock=threading.Lock()
    @app.before_request
    def auth():
        if password:
            a=request.authorization
            if not a or not hmac.compare_digest(a.username or "","admin") or not hmac.compare_digest(a.password or "",password):
                return Response("Authentication required",401,{"WWW-Authenticate":'Basic realm="Monitoring"'})
    @app.after_request
    def headers(r):
        r.headers["Cache-Control"]="no-store"
        r.headers["X-Frame-Options"]="DENY"
        r.headers["X-Content-Type-Options"]="nosniff"
        return r
    @app.get("/")
    def home(): return render_template("dashboard.html",csrf=csrf)
    @app.get("/api/state")
    def state():
        with m.lock: return jsonify(state=dict(m.state),history=list(m.history),error=m.error)
    def current():
        paths=sorted(m.root.glob("*/system_state.json"))
        if not paths: return None, {}
        p=paths[-1]
        try:
            if time.time()-p.stat().st_mtime>3: return None, {}
        except OSError: return None, {}
        s=read_json(p)
        return (p.parent,s) if s.get("running") else (None,{})
    def latest_jpeg(folder):
        """Read a fresh complete JPEG; transient Windows locks are retryable."""
        p=folder/"latest.jpg"
        try:
            st=p.stat()
            if time.time()-st.st_mtime>=2: return None, None
            data=p.read_bytes()
            if data.startswith(bytes.fromhex("FFD8")) and data.endswith(bytes.fromhex("FFD9")):
                return (p,st.st_mtime_ns),data
        except OSError:
            pass
        return None,None

    @app.get("/snapshot.jpg")
    def snapshot():
        folder,_=current()
        requested=request.args.get("session")
        if folder is None or (requested and folder.name!=requested):
            return Response("AI offline or session changed",503)
        _,data=latest_jpeg(folder)
        if data is None: return Response("No fresh JPEG",503)
        return Response(data,mimetype="image/jpeg")

    @app.get("/video_feed")
    def video_feed():
        requested=request.args.get("session")
        def frames():
            last=None
            last_good=time.monotonic()
            while True:
                folder,_=current()
                if folder is not None and requested and folder.name!=requested: return
                if folder is not None:
                    key,data=latest_jpeg(folder)
                    if data is not None:
                        last_good=time.monotonic()
                        if key!=last:
                            last=key
                            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                   +str(len(data)).encode("ascii")+b"\r\n\r\n"+data+b"\r\n")
                # Allow brief Windows file locks or publisher startup.
                if time.monotonic()-last_good>4: return
                time.sleep(.1)
        return Response(frames(),mimetype="multipart/x-mixed-replace; boundary=frame")
    @app.post("/api/ack")
    def ack():
        if not hmac.compare_digest(request.headers.get("X-CSRF-Token",""),csrf):
            return jsonify(error="invalid_csrf"),403
        body=request.get_json(silent=True) or {}
        with ack_lock:
            folder,s=current()
            if folder is None or not s.get("alarm_active") or body.get("event_id")!=s.get("event_id") or body.get("session")!=folder.name:
                return jsonify(error="event_changed_or_offline"),409
            if s.get("ai_state")=="FALL": return jsonify(error="blocked_fall"),409
            old=read_json(folder/"ack_request.json")
            result=read_json(folder/"ack_result.json")
            if old and old.get("request_id")!=result.get("request_id") and time.time()-old.get("created_at",0)<15:
                return jsonify(error="request_pending"),409
            rid=uuid.uuid4().hex
            if not atomic_json(folder/"ack_request.json",dict(request_id=rid,event_id=s["event_id"],session=folder.name,created_at=time.time())):
                return jsonify(error="write_failed"),503
            return jsonify(request_id=rid,session=folder.name),202
    @app.get("/api/ack/<session>/<rid>")
    def ack_result(session,rid):
        if not re.fullmatch(r"\d{8}_\d{6}_\d{6}",session) or not re.fullmatch(r"[0-9a-f]{32}",rid):
            return jsonify(error="invalid_id"),400
        r=read_json(m.root/session/"ack_result.json")
        return jsonify(status=r.get("status") if r.get("request_id")==rid else "pending")
    @app.get("/api/events")
    def events():
        with connect(m.db) as c:
            rows=c.execute("""SELECT e.*, (SELECT status FROM notifications n WHERE n.event_id=e.event_id AND kind='open') AS line_status FROM fall_events e ORDER BY detected_at DESC LIMIT 200""").fetchall()
        return jsonify([dict(r) for r in rows])
    @app.get("/api/stats")
    def stats():
        with connect(m.db) as c:
            rows=c.execute("SELECT substr(detected_at,1,10) AS day,count(*) AS count FROM fall_events WHERE test=0 GROUP BY day ORDER BY day DESC LIMIT 14").fetchall()
            counts=c.execute("SELECT count(*) total,coalesce(sum(status!='ACK'),0) pending FROM fall_events WHERE test=0").fetchone()
        return jsonify(days=[dict(r) for r in rows],**dict(counts))
    @app.get("/history.csv")
    def export():
        with connect(m.db) as c: rows=c.execute("SELECT * FROM fall_events ORDER BY detected_at DESC").fetchall()
        out=io.StringIO(); w=csv.writer(out); w.writerow(["event_id","session","detected_at","score","posture","status","acknowledged_at","test"]); w.writerows(rows)
        return Response("\ufeff"+out.getvalue(),mimetype="text/csv",headers={"Content-Disposition":"attachment; filename=fall_events.csv"})
    return app
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--demo",action="store_true"); ap.add_argument("--root",type=Path); ap.add_argument("--port",type=int,default=int(os.getenv("MONITOR_PORT","5000")))
    args=ap.parse_args()
    host=os.getenv("MONITOR_HOST","127.0.0.1"); pw=os.getenv("MONITOR_PASSWORD","")
    if host not in ("127.0.0.1","localhost","::1") and not pw: ap.error("Set MONITOR_PASSWORD for LAN access")
    root=args.root or (BASE/"demo_outputs" if args.demo else BASE.parent/"integrated_ab_outputs")
    db=BASE/"data"/("demo.db" if args.demo else "monitoring.db")
    print("Reading:",root,"Database:",db,flush=True)
    m=Monitor(root,db,args.demo); m.start()
    from werkzeug.serving import make_server
    server=make_server(host,args.port,create_app(m,pw),threaded=True)
    stop_file=os.getenv("HOME_MONITOR_STOP_FILE")
    def stop_watch():
        while not m.stop.wait(.3):
            if stop_file and Path(stop_file).exists():
                server.shutdown();return
    threading.Thread(target=stop_watch,daemon=True).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: m.stop.set();server.server_close()
