"""Notebook 影片預覽：原始影片或 PNG ZIP、GT 與實際 cache 分數，GIF + MP4。
原始媒體不包含於專案；選用者電腦的資料。沒有分數不假裝 NORMAL。
"""
from pathlib import Path
import numpy as np
from ms6_data import frames
from cv5_alarm import AdaptiveAlarm

def render(row,out,labels=None,times=None,scores=None,cues=None,params=None,title='RAW',max_seconds=30,focus=None,verification_events=None):
    import cv2
    from PIL import Image
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    times=np.asarray([] if times is None else times,float)
    scores=np.asarray([] if scores is None else scores,float)
    cues=np.asarray(np.zeros(len(times)) if cues is None else cues,float)
    if len(times)!=len(scores) or len(cues)!=len(times):raise ValueError('score timestamps mismatch')
    order=np.argsort(times);times=times[order];scores=scores[order];cues=cues[order]
    states=[];events=[]
    if params is not None:
        alarm=AdaptiveAlarm(**params)
        for t,p,c in zip(times,scores,cues):
            state,event=alarm.update(float(t),float(p),float(c));states.append(state)
            if event:events.append(float(t))
    start=max(0.,float(focus)-4) if focus is not None and np.isfinite(focus) else 0.
    event_rows=[] if verification_events is None else list(verification_events.sort_values('trigger').itertuples(index=False))
    gif=[];writer=None;next_t=start
    try:
        for t,frame,y in frames(row,labels):
            if t<start:continue
            if t>start+max_seconds:break
            if t+1e-8<next_t:continue
            next_t=t+1/6-1e-6
            h,w=frame.shape[:2];width=480;height=max(2,int(h*width/w)//2*2)
            frame=cv2.resize(frame,(width,height))
            i=np.searchsorted(times,t,side='right')-1
            fresh=i>=0 and t-times[i]<=.25
            gt='UNKNOWN' if y<0 else ('FALL' if y else 'ADL')
            cv2.rectangle(frame,(0,0),(width,min(height,98 if verification_events is not None else 72)),(10,10,10),-1)
            cv2.putText(frame,f'{title} | t={t:.2f}s | GT={gt}',(8,20),0,.48,(255,255,255),1)
            info='No model score' if not len(times) else 'WAITING / NO SCORE' if not fresh else f'Score={scores[i]:.3f}'+(f' | {states[i]}' if states else ' | untrained')
            col=(0,0,255) if fresh and states and states[i]=='FALL' else (255,255,255)
            if verification_events is not None:info='Stage1: '+info
            cv2.putText(frame,info,(8,43),0,.48 if verification_events is not None else .55,col,1)
            cv2.putText(frame,f'Sequence GT: {"FALL" if row.is_fall else "ADL"}',(8,64),0,.46,(255,255,255),1)
            if verification_events is not None:
                relevant=[e for e in event_rows if e.trigger<=t]
                if relevant:
                    e=relevant[-1];pending=t<e.alarm_time
                    state='PENDING' if pending else ('CONFIRMED' if e.accepted else 'REJECTED')
                    q=getattr(e,'verify_score',np.nan)
                    info=f'Stage2: {state}'+(f' | score={q:.3f}' if np.isfinite(q) and not pending else '')
                else:info='Stage2: no candidate'
                cv2.putText(frame,info,(8,85),0,.5,(0,200,255),1)
            if writer is None:
                writer=cv2.VideoWriter(str(path.with_suffix('.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),6,(width,height))
                if not writer.isOpened():writer.release();writer=None
            if writer is not None:writer.write(frame)
            gif.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
    finally:
        if writer is not None:writer.release()
    if not gif:raise ValueError('no preview frames')
    gif[0].save(path.with_suffix('.gif'),save_all=True,append_images=gif[1:],duration=167,loop=0)
    return path.with_suffix('.gif')
