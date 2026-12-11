"""Full-scene RGB embeddings + strictly causal alignment with v0.6 pose cache."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from ms6_data import frames
from fusion_data import fingerprint,urfd_labels
from ms6_features import VERSION as POSE_VERSION
VERSION='rgb8_resnet18_letterbox_10hz_v1'
DIM=512
STEPS=24

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def align(rgb_t,pose_t,max_age=.20):
    """Return index of latest prior pose, or -1; never use future frame."""
    rgb_t=np.asarray(rgb_t);pose_t=np.asarray(pose_t)
    ix=np.searchsorted(pose_t,rgb_t+1e-8,side='right')-1
    if not len(pose_t):return np.full(len(rgb_t),-1,dtype=np.int64)
    age=rgb_t-pose_t[np.maximum(ix,0)]
    return np.where((ix>=0)&(age<=max_age+1e-8),ix,-1)

def history(t,steps=STEPS):
    """Indices with left padding. Reset after gaps; no crossing sequence."""
    result=np.full((len(t),steps),-1,dtype=np.int64)
    start=0
    for i in range(len(t)):
        if i and t[i]-t[i-1]>.25:start=i
        a=np.arange(max(start,i-steps+1),i+1)
        result[i,-len(a):]=a
    return result

def encoder(device):
    import torch
    from torchvision.models import resnet18,ResNet18_Weights
    model=resnet18(weights=ResNet18_Weights.DEFAULT)
    h=hashlib.sha256()
    for x in model.state_dict().values():h.update(x.numpy().tobytes())
    model.fc=torch.nn.Identity()
    return model.eval().requires_grad_(False).to(device),h.hexdigest()

def preprocess(frame):
    import cv2
    h,w=frame.shape[:2];scale=224/max(h,w)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    img=np.full((224,224,3),[124,116,104],np.uint8)
    x,y=(224-nw)//2,(224-nh)//2
    img[y:y+nh,x:x+nw]=cv2.cvtColor(cv2.resize(frame,(nw,nh)),cv2.COLOR_BGR2RGB)
    return img

def extract(row,model,labels,device,batch=32):
    import torch
    chunks=[];images=[];times=[];ys=[];next_t=0.
    def flush():
        if not images:return
        x=torch.as_tensor(np.stack(images),device=device).permute(0,3,1,2).float()/255
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.inference_mode():z=model((x-mean)/std)
        chunks.append(z.cpu().numpy().astype(np.float16));images.clear()
    for t,frame,y in frames(row,labels):
        if t+1e-8<next_t:continue
        next_t=t+.1-1e-6
        images.append(preprocess(frame));times.append(t);ys.append(y)
        if len(images)>=batch:flush()
    flush()
    if not chunks:raise ValueError('no RGB frames')
    return np.concatenate(chunks),np.array(times),np.array(ys,np.int8)

def extract_all(manifest,device='cpu',out='outputs'):
    model,weight_hash=encoder(device);out=Path(out);cache=out/'rgb8_cache';cache.mkdir(parents=True,exist_ok=True)
    sig=hashlib.sha256((VERSION+weight_hash).encode())
    for p in ('rgb8_data.py','ms6_data.py','fusion_data.py'):sig.update(Path(p).read_bytes())
    labels=urfd_labels('data/URFD');chunks=[];audit=[]
    for j,row in enumerate(manifest.itertuples(index=False),1):
        print(f'[{j}/{len(manifest)}] {row.video}',flush=True)
        try:
            key=hashlib.sha256((fingerprint(row,'rgb8')+sig.hexdigest()).encode()).hexdigest();f=cache/(key+'.npz')
            if f.exists():
                with np.load(f,allow_pickle=False) as z:R,T,Y=[z[k] for k in ('R','T','Y')]
            else:
                R,T,Y=extract(row,model,labels,device)
                tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,R=R,T=T,Y=Y);tmp.replace(f)
            if R.shape!=(len(T),DIM) or len(Y)!=len(T) or not len(T) or not np.isfinite(R).all() or np.any(np.diff(T)<=0):raise ValueError('invalid RGB cache')
            chunks.append(dict(R=R,T=T,Y=Y,V=np.repeat(row.video,len(T)),D=np.repeat(row.dataset,len(T)),S=np.repeat(row.split,len(T))))
        except Exception as e:audit.append(dict(video=row.video,dataset=row.dataset,split=row.split,reason=str(e)))
        pd.DataFrame(audit,columns=['video','dataset','split','reason']).to_csv(out/'rgb8_audit.csv',index=False)
    if not chunks:raise ValueError('no usable RGB sequences')
    data={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    np.savez_compressed(out/'rgb8_frames.npz',**data,version=np.array(VERSION),encoder_hash=np.array(weight_hash),manifest_hash=np.array(sha('data/manifest_fusion.csv')))
    return data

def load():
    m=pd.read_csv('data/manifest_fusion.csv')
    assert m.video.is_unique and m.groupby(['dataset','group']).split.nunique().max()==1
    with np.load('outputs/rgb8_frames.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    with np.load('outputs/ms6_windows.npz',allow_pickle=False) as f:p={k:f[k] for k in f.files}
    assert str(d['version'])==VERSION and str(p['version'])==POSE_VERSION
    assert str(d['manifest_hash'])==sha('data/manifest_fusion.csv')
    for a in (d,p):
        ref=m.set_index('video').loc[a['V']]
        assert np.array_equal(ref.split.to_numpy(),a['S']) and np.array_equal(ref.dataset.to_numpy(),a['D'])
    H=np.full((len(d['T']),STEPS),-1,np.int64);P=np.full(len(H),-1,np.int64)
    for v in np.unique(d['V']):
        ix=np.flatnonzero(d['V']==v);ix=ix[np.argsort(d['T'][ix])]
        j=np.flatnonzero(p['V']==v);j=j[np.argsort(p['T'][j])]
        h=history(d['T'][ix]);H[ix]=np.where(h>=0,ix[np.maximum(h,0)],-1)
        a=align(d['T'][ix],p['T'][j])
        if len(j):P[ix]=np.where(a>=0,j[np.maximum(a,0)],-1)
    d.update(H=H,P=P,X=p['X'],M=p['M'])
    return m,d
