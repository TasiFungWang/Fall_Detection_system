"""逐影片提取完整骨架窗口；缓存每段視頻全部窗口，訓練再下採樣。"""
import numpy as np
from enhanced_features import EnhancedBuffer,raw_features,DIM,SEQ_LEN,VERSION

def extract(path,model):
    import cv2
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():cap.release();raise ValueError('cannot open')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0:cap.release();raise ValueError('invalid FPS')
    n=0;buffers={};records={};counts={}
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            t=n/fps;n+=1
            for i,b,k in model.track(frame):
                r=raw_features(b,k)
                if r is not None:counts[i]=counts.get(i,0)+1
                if i not in buffers:buffers[i]=EnhancedBuffer()
                w=buffers[i].update(t,r)
                if w is not None:records.setdefault(i,[]).append((t,w))
    finally:cap.release()
    return records.get(max(counts,key=counts.get),[]) if counts else []

def extract_manifest(manifest,device=None,weights='yolo11n-pose.pt'):
    import pandas as pd
    from pose_model import PoseModel
    X=[];Y=[];G=[];V=[];T=[];audit=[]
    for j,row in enumerate(manifest.itertuples(),1):
        print(f'[{j}/{len(manifest)}] {row.video}',flush=True)
        try:
            rec=extract(row.video,PoseModel(weights,device))
            if not rec: raise ValueError('no valid windows')
            for t,w in rec:
                X.append(w);Y.append(int(pd.notna(row.fall_start) and pd.notna(row.fall_end) and row.fall_start<=t<=row.fall_end))
                G.append(str(row.subject));V.append(str(row.video));T.append(t)
        except Exception as e:audit.append(dict(video=row.video,reason=str(e)))
    return dict(X=np.asarray(X,np.float32).reshape(-1,SEQ_LEN,DIM),Y=np.asarray(Y,np.float32),G=np.asarray(G,str),V=np.asarray(V,str),T=np.asarray(T,float),version=np.array(VERSION)),pd.DataFrame(audit,columns=['video','reason'])
