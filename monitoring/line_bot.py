import os, re, uuid, requests
from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(__file__).with_name(".env"))
def enabled():
    return os.getenv("LINE_ENABLED","false").lower()=="true"
def configured():
    return bool(os.getenv("LINE_CHANNEL_ACCESS_TOKEN","").strip() and re.fullmatch(r"U[0-9a-fA-F]{32}",os.getenv("LINE_USER_ID","").strip()))
def push(message,key):
    if not enabled() or not configured(): return "disabled", "LINE not enabled or configured"
    try:
        r=requests.post("https://api.line.me/v2/bot/message/push",
            headers={"Authorization":"Bearer "+os.environ["LINE_CHANNEL_ACCESS_TOKEN"].strip(),
                     "X-Line-Retry-Key":key},
            json={"to":os.environ["LINE_USER_ID"].strip(),"messages":[{"type":"text","text":message}]},
            timeout=(3,8))
        if r.status_code==200 or (r.status_code==409 and r.headers.get("x-line-accepted-request-id")): return "accepted",""
        return ("retry" if r.status_code>=500 or r.status_code==429 else "failed"),f"HTTP {r.status_code}"
    except requests.RequestException as exc:
        return "retry",type(exc).__name__
if __name__=="__main__":
    status,error=push("【測試】智慧居家跌倒監控：LINE 推播測試，並非真實跌倒。",str(uuid.uuid4()))
    print(status,error)
    raise SystemExit(0 if status=="accepted" else 1)
