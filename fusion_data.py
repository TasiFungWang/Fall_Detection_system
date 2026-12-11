"""v0.4: 原始影片與 URFD PNG ZIP 轉成同一 68 維歷史窗口。
標籤只用已知區間/影格；URFD 深度姿態標註需與 RGB 編號吻合。
"""
import re, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from enhanced_features import EnhancedBuffer,raw_features,VERSION,SEQ_LEN,DIM

def groups_plan(manifest,seed=42):
    """固定分組：GMD subject、Le2i scene、URFD sequence stratified。"""
    rng=np.random.default_rng(seed)
    out=[]
    for dataset,sub in manifest.groupby('dataset',sort=True):
        if dataset=='URFD':
            for label,part in sub.groupby('is_fall'):
                g=np.array(sorted(part.group.unique()));rng.shuffle(g)
                a=max(1,round(len(g)*.2));b=max(1,round(len(g)*.2))
                for role,gs in [('test',g[:a]),('val',g[a:a+b]),('train',g[a+b:])]:
                    out.extend((dataset,x,role) for x in gs)
        elif dataset=='GMDCSA24':
            from sklearn.model_selection import GroupShuffleSplit
            g=np.array(sorted(sub.group.unique()))
            if len(g)<3:raise ValueError('GMD needs >=3 subjects')
            trval,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(g,groups=g))
            tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(g[trval],groups=g[trval]))
            for role,gs in [('test',g[te]),('val',g[trval][va]),('train',g[trval][tr])]:
                out.extend((dataset,x,role) for x in gs)
        else:
            g=np.array(sorted(sub.group.unique()));rng.shuffle(g)
            if len(g)<3: raise ValueError(f'{dataset} needs >=3 groups')
            for role,gs in [('test',g[:1]),('val',g[1:2]),('train',g[2:])]:
                out.extend((dataset,x,role) for x in gs)
    return pd.DataFrame(out,columns=['dataset','group','split'])

def manifest_build(root='data'):
    root=Path(root)
    g=pd.read_csv(root/'manifest.csv')
    g=g.assign(group=g.subject.astype(str),is_fall=g.fall_start.notna().astype(int))
    l=pd.read_csv(root/'manifest_le2i_test.csv')
    verified=root/'le2i_verified_normal.txt'
    normal=set(verified.read_text(encoding='utf-8-sig').splitlines()) if verified.exists() else set()
    l=l[l.fall_start.notna()|l.video.isin(normal)].copy()
    l=l.assign(group=l.scene.astype(str),is_fall=l.fall_start.notna().astype(int))
    u=[]
    for prefix,folder,count,label in [('fall','Fall',30,1),('adl','ADL',40,0)]:
        for n in range(1,count+1):
            seq=f'{prefix}-{n:02d}'
            u.append(dict(video=(root/'URFD'/folder/(seq+'-cam0-rgb.zip')).as_posix(),
                          dataset='URFD',group=seq,is_fall=label,fall_start=np.nan,fall_end=np.nan))
    cols=['video','dataset','group','is_fall','fall_start','fall_end']
    m=pd.concat([g[cols],l[cols],pd.DataFrame(u)[cols]],ignore_index=True)
    if m.video.duplicated().any():raise ValueError('duplicate video')
    return m.merge(groups_plan(m),on=['dataset','group'],validate='many_to_one')

def image_index(name):
    m=re.search(r'(\d+)\.png$',Path(name).name,re.I)
    if not m:raise ValueError('invalid PNG frame: '+name)
    return int(m.group(1))

def timeline(path,ids):
    raw=pd.read_csv(path,header=None,sep=r'[,;\s]+',engine='python')
    vals=raw.iloc[:,:2].apply(pd.to_numeric,errors='coerce')
    if vals.iloc[0].isna().any(): vals=vals.iloc[1:]
    if vals.empty or vals.isna().any().any():raise ValueError('bad sync CSV')
    n,t=vals.to_numpy(float).T
    if not np.isfinite(n).all() or not np.isfinite(t).all() or not np.all(n==n.astype(int)) or len(set(n))!=len(n):raise ValueError('invalid sync IDs')
    lookup=dict(zip(n.astype(int),t/1000))
    if not all(i in lookup for i in ids):raise ValueError('RGB/sync ID mismatch')
    ts=np.array([lookup[i] for i in ids])
    if not np.all(np.diff(ts)>0):raise ValueError('nonmonotonic time')
    return ts-ts[0]

def urfd_labels(root):
    result={}
    for name in ('falls','adls'):
        p=Path(root)/'labels'/f'urfall-cam0-{name}.csv'
        d=pd.read_csv(p,header=None)
        for seq,frame,label in d.iloc[:,:3].itertuples(index=False,name=None):
            seq=str(seq).strip().lower()
            match=re.fullmatch(r'(fall|adl)-(\d+)',seq)
            if not match:continue
            seq=f'{match.group(1)}-{int(match.group(2)):02d}'
            f=float(frame);y=float(label)
            if not f.is_integer() or y not in (-1,0,1):raise ValueError(f'invalid label {seq}')
            k=(seq,int(f))
            if k in result and result[k]!=int(y):raise ValueError('conflicting label')
            result[k]=int(y)
    if not result:raise ValueError('empty URFD labels')
    return result

def extract_urfd(row,model,labels):
    import cv2
    path=Path(row.video);seq=row.group
    buffers={};counts={};records={}
    with zipfile.ZipFile(path) as z:
        names=sorted([x for x in z.namelist() if x.lower().endswith('.png') and not x.startswith('__MACOSX/')],key=image_index)
        ids=[image_index(x) for x in names]
        if len(ids)<2 or len(set(ids))!=len(ids):raise ValueError('bad PNG frame IDs')
        ts=timeline(path.parent/(seq+'-data.csv'),ids)
        if row.is_fall and not any(labels.get((seq,i))==0 for i in ids):
            raise ValueError('no aligned falling-transition label')
        for name,i,t in zip(names,ids,ts):
            # ADL 全段為非跌倒事件，即使正常躺下。
            lbl=labels.get((seq,i))
            y=0 if not row.is_fall else (-1 if lbl is None else int(lbl in (0,1)))
            image=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
            if image is None:raise ValueError('invalid PNG')
            for track,b,k in model.track(image):
                raw=raw_features(b,k)
                if raw is not None:counts[track]=counts.get(track,0)+1
                buf=buffers.setdefault(track,EnhancedBuffer())
                w=buf.update(float(t),raw)
                if w is not None:records.setdefault(track,[]).append((float(t),w,y))
    return records.get(max(counts,key=counts.get),[]) if counts else []

def fingerprint(row,weights):
    # 檔案變更時重建該影片 cache，模型與標籤亦納入。
    p=Path(row.video)
    paths=[p]
    if row.dataset=='URFD':
        paths+=[p.parent/(row.group+'-data.csv'),p.parent.parent/'labels'/'urfall-cam0-falls.csv',p.parent.parent/'labels'/'urfall-cam0-adls.csv']
    h=hashlib.sha256((str(row)+VERSION+'fusion_cache_v1'+str(weights)).encode())
    for x in paths:
        st=x.stat();h.update(str((x,st.st_size,st.st_mtime_ns)).encode())
    if Path(weights).is_file():
        st=Path(weights).stat();h.update(str((st.st_size,st.st_mtime_ns)).encode())
    return h.hexdigest()

def extract_all(manifest,weights='yolo11n-pose.pt',device=0,out='outputs'):
    from pose_model import PoseModel
    from enhanced_dataset import extract
    out=Path(out);cache=out/'fusion_cache';cache.mkdir(parents=True,exist_ok=True)
    labels=urfd_labels(Path('data/URFD'))
    chunks=[];audit=[]
    for j,row in enumerate(manifest.itertuples(index=False),1):
        print(f'[{j}/{len(manifest)}] {row.video}',flush=True)
        try:
            key=fingerprint(row,weights);f=cache/(key+'.npz')
            if f.exists():
                with np.load(f,allow_pickle=False) as z:X,Y,T=[z[k] for k in ('X','Y','T')]
            else:
                model=PoseModel(weights,device)
                if row.dataset=='URFD':rec=extract_urfd(row,model,labels)
                else:
                    rec=[(t,w,int(pd.notna(row.fall_start) and row.fall_start<=t<=row.fall_end)) for t,w in extract(row.video,model)]
                if not rec:raise ValueError('no valid windows')
                T=np.array([r[0] for r in rec],float);X=np.array([r[1] for r in rec],np.float32);Y=np.array([r[2] for r in rec],np.int8)
                temp=f.with_suffix('.tmp.npz');np.savez_compressed(temp,X=X,Y=Y,T=T);temp.replace(f)
            if not len(X) or X.shape[1:]!=(SEQ_LEN,DIM):raise ValueError('invalid shape')
            chunks.append(dict(X=X,Y=Y,T=T,V=np.repeat(row.video,len(X)),D=np.repeat(row.dataset,len(X)),S=np.repeat(row.split,len(X))))
        except Exception as e:audit.append(dict(video=row.video,dataset=row.dataset,split=row.split,reason=str(e)))
        pd.DataFrame(audit,columns=['video','dataset','split','reason']).to_csv(out/'fusion_audit.csv',index=False)
    if not chunks:raise ValueError('no usable data')
    data={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    np.savez_compressed(out/'fusion_windows.npz',**data,version=np.array(VERSION))
    return data,pd.DataFrame(audit)
