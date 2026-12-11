"""保留同一 manifest，直接 RGB extraction；每影片獨立可續跑。"""
from pathlib import Path
import hashlib,zipfile
import numpy as np,pandas as pd
from fusion_data import image_index,timeline,urfd_labels,fingerprint
from ms6_features import MultiBuffer,VERSION,TOTAL,DIM

def frames(row,labels=None):
    import cv2
    path=Path(row.video)
    if row.dataset=='URFD':
        seq=row.group
        with zipfile.ZipFile(path) as z:
            names=sorted([x for x in z.namelist() if x.lower().endswith('.png') and not x.startswith('__MACOSX/')],key=image_index)
            ids=[image_index(x) for x in names]
            if len(ids)<2 or len(set(ids))!=len(ids):raise ValueError('bad PNG IDs')
            ts=timeline(path.parent/(seq+'-data.csv'),ids)
            if labels is not None and row.is_fall and not any(labels.get((seq,i))==0 for i in ids):raise ValueError('no aligned transition')
            for i,name,t in zip(ids,names,ts):
                frame=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
                if frame is None:raise ValueError('bad PNG')
                lbl=None if labels is None else labels.get((seq,i))
                y=0 if not row.is_fall else (-1 if lbl is None else int(lbl in (0,1)))
                yield float(t),frame,y
    else:
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():raise ValueError('cannot open video')
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps<=0:raise ValueError('bad FPS')
            i=0
            while True:
                ok,f=cap.read()
                if not ok:break
                t=i/fps;i+=1
                y=int(pd.notna(row.fall_start) and row.fall_start<=t<=row.fall_end)
                yield t,f,y
        finally:cap.release()

def extract(row,model,labels):
    buffers={};counts={};records={}
    for t,frame,y in frames(row,labels):
        for track,b,k in model.track(frame):
            buf=buffers.setdefault(track,MultiBuffer())
            z=buf.update(t,b,k)
            if z is not None:
                x,m=z;counts[track]=counts.get(track,0)+1
                records.setdefault(track,[]).append((t,x,m,y))
    return records.get(max(counts,key=counts.get),[]) if counts else []

def extract_all(manifest,weights='yolo11n-pose.pt',device=0,out='outputs'):
    from pose_model import PoseModel
    # 先解析並定位真實 YOLO 權重，確保快取依權重內容，而不是僅檔名。
    probe=PoseModel(weights,device)
    wp=Path(getattr(probe.model,"ckpt_path",None) or weights)
    if not wp.is_file():raise FileNotFoundError(f'pose weights {wp}')
    h=hashlib.sha256()
    with wp.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    for mod in ('ms6_features.py','ms6_data.py','enhanced_features.py','pose_model.py','fall_detector.py','fusion_data.py'):
        h.update(Path(mod).read_bytes())
    signature=h.hexdigest()
    del probe
    out=Path(out);cache=out/'ms6_cache';cache.mkdir(parents=True,exist_ok=True)
    labels=urfd_labels(Path('data/URFD'))
    chunks=[];audit=[]
    for j,row in enumerate(manifest.itertuples(index=False),1):
        print(f'[{j}/{len(manifest)}] {row.video}',flush=True)
        try:
            key=hashlib.sha256((fingerprint(row,wp)+VERSION+signature).encode()).hexdigest()
            f=cache/(key+'.npz')
            if f.exists():
                with np.load(f,allow_pickle=False) as z:X,M,Y,T=[z[k] for k in ('X','M','Y','T')]
            else:
                rec=extract(row,PoseModel(str(wp),device),labels)
                if not rec:raise ValueError('no valid windows')
                T=np.array([r[0] for r in rec],float);X=np.array([r[1] for r in rec],np.float32)
                M=np.array([r[2] for r in rec],bool);Y=np.array([r[3] for r in rec],np.int8)
                tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,X=X,M=M,Y=Y,T=T);tmp.replace(f)
            if X.shape[1:]!=(TOTAL,DIM) or M.shape!=(len(X),3) or not len(X):raise ValueError('bad cache shape')
            chunks.append(dict(X=X,M=M,Y=Y,T=T,V=np.repeat(row.video,len(X)),D=np.repeat(row.dataset,len(X)),S=np.repeat(row.split,len(X))))
        except Exception as e:audit.append(dict(video=row.video,dataset=row.dataset,split=row.split,reason=str(e)))
        pd.DataFrame(audit,columns=['video','dataset','split','reason']).to_csv(out/'ms6_audit.csv',index=False)
    if not chunks:raise ValueError('no usable windows')
    data={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    np.savez_compressed(out/'ms6_windows.npz',**data,version=np.array(VERSION),pose_weights=np.array(weights))
    return data,pd.DataFrame(audit)
