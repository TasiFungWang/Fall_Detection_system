import numpy as np,pandas as pd,torch
from torch import nn
from joint9_model import JointNet,KINDS
CONFIG=dict(epochs=10,lr=.0005,weight_decay=.008,seed=2026,max_bag=160,sequence_weight=.65)
def usable(d,kind):
    branches=KINDS[kind]
    return (d['M'].any(1) if 'pose' in branches else np.zeros(len(d['T']),bool)) | (d['Q'].astype(bool) if ('rgb' in branches or 'motion' in branches) else False)
def batch(d,ix,device,aug=False):
    h=d['H'][ix];j=np.maximum(h,0)
    q=(h>=0)&d['Q'][j]
    r=d['A' if aug else 'R'][j].astype(np.float32);r[~q]=0
    g=d['G'][j].astype(np.float32);g[~q]=0
    return tuple(torch.as_tensor(a,device=device) for a in (d['X'][ix].astype(np.float32),d['M'][ix].astype(bool),r,g,q))
def predict(net,d,ix,device):
    net.eval();out=[]
    with torch.inference_mode():
        for i in range(0,len(ix),128):out.extend(net(*batch(d,ix[i:i+128],device)).sigmoid().cpu().numpy())
    return np.array(out)
def bag_indices(ix,y,rng,cap):
    # Evenly stratified across clip; additionally keep annotated positive points.
    if len(ix)<=cap:return ix
    bins=np.array_split(ix,cap);a=np.array([rng.choice(b) for b in bins])
    pos=ix[y[ix]==1]
    if len(pos) and not (y[a]==1).any():a[len(a)//2]=rng.choice(pos)
    return np.sort(a)
def mil(logits,label):
    # Negative: penalize high-scoring false windows; positive: require at least one strong window.
    # max-logit aggregation is compatible with causal local scoring; no future context at inference.
    return nn.functional.binary_cross_entropy_with_logits(logits.max().reshape(1),label.reshape(1))
def fit(kind,d,m,ix,device,config=None,val_ix=None):
    c=CONFIG|(config or {});torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed'])
    net=JointNet(kind).to(device);opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    y=d['Y'];v=d['V'];ok=usable(d,kind);ix=ix[ok[ix]]
    groups={x:ix[v[ix]==x] for x in np.unique(v[ix])}
    meta=m.set_index('video');names=list(groups)
    if not names or set(meta.loc[names].is_fall)!={0,1}:raise ValueError('training fold lacks covered classes')
    counts=meta.loc[names].groupby(['dataset','is_fall']).size()
    base=np.array([1/np.sqrt(counts.loc[(meta.loc[n,'dataset'],meta.loc[n,'is_fall'])]) for n in names]);weights=base.copy()
    log=[]
    for epoch in range(c['epochs']):
        net.train();total=win=seq=correct=known=0
        for j in rng.choice(len(names),len(names),replace=True,p=weights/weights.sum()):
            n=names[j];idx=bag_indices(groups[n],y,rng,c['max_bag'])
            logits=net(*batch(d,idx,device,aug=rng.random()<.5))
            yy=torch.as_tensor(y[idx],device=device,dtype=torch.float32);k=yy>=0
            window=nn.functional.binary_cross_entropy_with_logits(logits[k],yy[k]) if k.any() else logits.sum()*0
            label=torch.tensor(float(meta.loc[n,'is_fall']),device=device)
            sequence=mil(logits,label);loss=window+(0 if kind=='A' else c['sequence_weight'])*sequence
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            total+=loss.item();win+=window.item();seq+=sequence.item();correct+=int(((logits[k]>=0)==(yy[k]==1)).sum());known+=int(k.sum())
        row=dict(epoch=epoch+1,train_loss=total/len(names),window_loss=win/len(names),sequence_loss=seq/len(names),window_accuracy=correct/max(known,1));
        if val_ix is not None:
            j=val_ix[y[val_ix]>=0]
            if len(j):
                pv=np.clip(predict(net,d,j,device),1e-6,1-1e-6)
                row['val_window_loss']=float(np.mean(-(y[j]*np.log(pv)+(1-y[j])*np.log(1-pv))))
                row['val_window_accuracy']=float(np.mean((pv>=.5)==y[j]))
        log.append(row);print(kind,row,flush=True)
        if epoch in (2,5,8):
            hard=[]
            for n in names:
                ii=groups[n][::3];p=predict(net,d,ii,device)
                hard.append(float(p.max()) if meta.loc[n,'is_fall']==0 else 0.)
            weights=base*(1+np.asarray(hard))
    return net,pd.DataFrame(log)
