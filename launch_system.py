"""Windows/console launcher. Stop via stop_system.bat or Ctrl+C."""
import argparse,os,sys,time,subprocess,webbrowser,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CONTROL=ROOT/"monitoring"/".launcher"
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--camera",type=int,default=0);ap.add_argument("--port",default="COM4");ap.add_argument("--stop",action="store_true");a=ap.parse_args()
    CONTROL.mkdir(exist_ok=True)
    request=CONTROL/"stop.request"
    if a.stop: request.touch();print("Stop requested.");return
    lock=CONTROL/"running.lock"
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    except FileExistsError:
        raise SystemExit("Launcher lock exists. If all processes are stopped, remove monitoring/.launcher/running.lock.")
    request.unlink(missing_ok=True)
    children={}
    def start(name,folder,script,*args):
        flag=CONTROL/(name+".stop");flag.unlink(missing_ok=True)
        env=dict(os.environ,HOME_MONITOR_STOP_FILE=str(flag))
        p=subprocess.Popen([sys.executable,script,*args],cwd=ROOT/folder,env=env)
        children[name]=(p,flag);return p
    def stop(name):
        if name not in children:return
        p,flag=children[name];flag.touch()
        try:p.wait(timeout=12)
        except subprocess.TimeoutExpired:
            print("WARNING forced stop:",name);p.terminate();p.wait(timeout=5)
    try:
        started=time.time()
        web=start("web","monitoring","app.py")
        ai=start("ai","realtime","realtime_integrated_ab_v2.py","--camera",str(a.camera))
        # Wait for fresh AI state to avoid connecting bridge to previous session.
        while not request.exists() and ai.poll() is None and web.poll() is None:
            paths=sorted((ROOT/"integrated_ab_outputs").glob("*/system_state.json"))
            if paths:
                try:
                    p=paths[-1];s=json.loads(p.read_text())
                    if p.stat().st_mtime>=started and s.get("running"):
                        start("bridge","realtime","arduino_bridge_v2.py","--port",a.port);break
                except (OSError,ValueError):pass
            time.sleep(.3)
        from dotenv import dotenv_values
        port=dotenv_values(ROOT/"monitoring"/".env").get("MONITOR_PORT") or "5000"
        if not request.exists() and web.poll() is None:webbrowser.open("http://127.0.0.1:"+port)
        while not request.exists() and all(p.poll() is None for p,_ in children.values()):time.sleep(.5)
    except KeyboardInterrupt:pass
    finally:
        # AI first, bridge retains pending alarm, web gets chance to ingest final events.
        try:
            stop("ai");time.sleep(.7);stop("bridge");stop("web")
        finally:lock.unlink(missing_ok=True);request.unlink(missing_ok=True)
if __name__=="__main__":main()
