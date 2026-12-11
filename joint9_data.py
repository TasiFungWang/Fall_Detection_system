"""Joint extraction: same causal track for ROI, pose and motion; independent per-video cache."""
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
from ms6_data import frames
from ms6_features import MultiBuffer,TOTAL,DIM as POSE_DIM
from rgb8_data import encoder,preprocess,sha,history
from fusion_data import fingerprint,urfd_labels
VERSION='joint9_roi_motion_v1'
STEPS=24
RGB_DIM=1024
MOTION_DIM=10

def crop(frame,b,scale):
    h,w=frame.shape[:2];x1,y1,x2,y2=map(float,b);cx=(x1+x2)/2;cy=(y1+y2)/2
    bw=max(2,x2-x1)*scale;bh=max(2,y2-y1)*scale
    x1=max(0,int(cx-bw/2));x2=min(w,int(np.ceil(cx+bw/2)))
    y1=max(0,int(cy-bh/2));y2=min(h,int(np.ceil(cy+bh/2)))
    if x2<=x1 or y2<=y1:return None
    return frame[y1:y2,x1:x2]
def motion(box,prev,t,pt,img,old):
    x1,y1,x2,y2=box;w=max(x2-x1,1e-5);h=max(y2-y1,1e-5)
    cx=(x1+x2)/2;cy=(y1+y2)/2
    a=np.zeros(MOTION_DIM,np.float32);a[:4]=[cx,cy,w,h]
    if prev is not None and 0<t-pt<=.25:
        dt=t-pt;px,py,pw,ph=prev[:4]
        a[4:8]=[(cx-px)/dt,(cy-py)/dt,(w-pw)/dt,(h-ph)/dt]
        if old is not None:a[8]=np.abs(img.astype(np.float32)-old).mean()/255
        a[9]=1
    return np.clip(a,-10,10)
def extract(row,pose,cnn,labels,device,aug):
    import torch,cv2
    rng=np.random.default_rng(int(hashlib.sha256(str(row.video).encode()).hexdigest()[:8],16));flip=bool(rng.integers(2));gain=float(rng.uniform(.75,1.25));offset=float(rng.uniform(-20,20))
    out=[];imgs=[];augimgs=[];emb=[];augemb=[];next_t=0.;active=None;last_seen=-np.inf;buf=MultiBuffer();prev=None;pt=None;old=None;segment=0
    def encode(images):
        x=torch.as_tensor(np.stack(images),device=device).permute(0,3,1,2).float()/255
        with torch.inference_mode():
            z=cnn((x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None])
        return z.cpu().numpy().reshape(-1,RGB_DIM).astype(np.float16)
    def flush():
        if imgs:emb.append(encode(imgs));imgs.clear()
        if augimgs:augemb.append(encode(augimgs));augimgs.clear()
    for t,frame,y in frames(row,labels):
        if t+1e-8<next_t:continue
        next_t=t+.1-1e-6
        tracks=pose.track(frame);by={i:(b,k) for i,b,k in tracks}
        # Select largest initial detection; hold identity until absent > .5s.
        if active not in by and t-last_seen>.5 and tracks:
            active=max(tracks,key=lambda r:max(0,r[1][2]-r[1][0])*max(0,r[1][3]-r[1][1]))[0]
            buf=MultiBuffer();prev=None;pt=None;old=None;segment+=1
        x=np.zeros((TOTAL,POSE_DIM),np.float32);m=np.zeros(3,bool);g=np.zeros(MOTION_DIM,np.float32);valid=False
        if active in by:
            last_seen=t;b,k=by[active];z=buf.update(t,b,k)
            if z is not None:x,m=z
            roi=crop(frame,b,1.15);ctx=crop(frame,b,1.8)
            if roi is not None and ctx is not None:
                valid=True;rgb=[preprocess(roi),preprocess(ctx)]
                small=cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(32,32))
                h,w=frame.shape[:2];box=np.asarray(b)/[w,h,w,h]
                g=motion(box,prev,t,pt,small,old);prev=g;pt=t;old=small
            else:rgb=[preprocess(frame)]*2
        else:rgb=[preprocess(frame)]*2
        # Full-frame fallback on missing ROI explicitly marked; not fed to ROI branch.
        imgs.extend(rgb)
        if aug:
            for im in rgb:
                im=im[:,::-1] if flip else im
                im=np.clip(im.astype(np.float32)*gain+offset,0,255).astype(np.uint8)
                im=im.copy();im[80:104,80:104]=124
                augimgs.append(im)
        out.append((t,y,x,m,g,valid,segment))
        if len(imgs)>=32:flush()
    flush()
    if not out:raise ValueError('no RGB frames')
    T,Y,X,M,G,Q,J=map(np.asarray,zip(*out));R=np.concatenate(emb)
    A=np.concatenate(augemb) if aug else R
    return dict(T=T,Y=Y.astype(np.int8),X=X.astype(np.float16),M=M,G=G,Q=Q,J=J,R=R,A=A)

def build(m,weights='yolo11n-pose.pt',device='cpu'):
    from pose_model import PoseModel
    probe=PoseModel(weights,0 if device=='cuda' else 'cpu')
    wp=Path(getattr(probe.model,'ckpt_path',None) or weights)
    cnn,eh=encoder(device);signature=hashlib.sha256((VERSION+eh+sha(wp)).encode())
    for name in ('joint9_data.py','ms6_features.py','enhanced_features.py','ms6_data.py','rgb8_data.py','pose_model.py','fusion_data.py','fall_detector.py'):
        signature.update(Path(name).read_bytes())
    del probe
    root=Path('outputs');cache=root/'joint9_cache';cache.mkdir(parents=True,exist_ok=True)
    labels=urfd_labels('data/URFD');parts=[];audit=[]
    for i,r in enumerate(m.itertuples(index=False),1):
        print(i,len(m),r.video,flush=True)
        try:
            key=hashlib.sha256((fingerprint(r,wp)+signature.hexdigest()).encode()).hexdigest();f=cache/(key+'.npz')
            if f.exists():
                with np.load(f,allow_pickle=False) as z:a={k:z[k] for k in z.files}
            else:
                a=extract(r,PoseModel(str(wp),0 if device=='cuda' else 'cpu'),cnn,labels,device,r.split!='test')
                tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**a);tmp.replace(f)
            n=len(a['T'])
            if not n or a['X'].shape!=(n,TOTAL,POSE_DIM) or a['R'].shape!=(n,RGB_DIM) or a['G'].shape!=(n,MOTION_DIM) or a['A'].shape!=(n,RGB_DIM) or a['M'].shape!=(n,3) or not all(np.isfinite(a[k]).all() for k in ('R','A','G','X')) or np.any(np.diff(a['T'])<=0):raise ValueError('bad cache')
            a.update(V=np.repeat(r.video,n),D=np.repeat(r.dataset,n),S=np.repeat(r.split,n));parts.append(a)
        except Exception as e:audit.append(dict(video=r.video,dataset=r.dataset,reason=str(e)))
        pd.DataFrame(audit,columns=['video','dataset','reason']).to_csv(root/'joint9_audit.csv',index=False)
    if not parts:raise ValueError('no usable sequences')
    d={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    np.savez_compressed(root/'joint9_data.npz',**d,version=np.array(VERSION),manifest_hash=np.array(sha('data/manifest_fusion.csv')),signature=np.array(signature.hexdigest()))
    return d

def load():
    m=pd.read_csv('data/manifest_fusion.csv')
    assert m.video.is_unique and m.groupby(['dataset','group']).split.nunique().max()==1
    with np.load('outputs/joint9_data.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    assert str(d['version'])==VERSION and str(d['manifest_hash'])==sha('data/manifest_fusion.csv')
    lookup=m.set_index('video').loc[d['V']]
    assert np.array_equal(lookup.split.to_numpy(),d['S']) and np.array_equal(lookup.dataset.to_numpy(),d['D'])
    H=np.full((len(d['T']),STEPS),-1,np.int64)
    for v in np.unique(d['V']):
        ix=np.flatnonzero(d['V']==v);ix=ix[np.argsort(d['T'][ix])]
        for segment in np.unique(d['J'][ix]):
            j=ix[d['J'][ix]==segment];h=history(d['T'][j],STEPS);H[j]=np.where(h>=0,j[np.maximum(h,0)],-1)
    d['H']=H
    return m,d
