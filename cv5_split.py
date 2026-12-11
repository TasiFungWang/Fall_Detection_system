"""只使用 v0.4 train/val 作為開發資料；原 test 不重新分割。"""
import numpy as np
import pandas as pd

def plan(manifest,k=3,seed=2026):
    m=manifest.copy()
    if m.video.duplicated().any():raise ValueError('duplicate video')
    if not set(m.split)<= {'train','val','test'}:raise ValueError('unknown split')
    if m.groupby(['dataset','group']).split.apply(lambda x: ('test' in set(x)) and len(set(x))>1).any():
        raise ValueError('test group overlaps development')
    dev=m[m.split!='test']
    if set(dev.dataset)!=set(m.dataset):
        raise ValueError('A dataset has no development groups')
    counts=[]
    for ds,d in dev.groupby('dataset',sort=True):
        parts=[d] if ds!='URFD' else [part for _,part in d.groupby('is_fall')]
        counts.extend((ds,part.group.nunique()) for part in parts)
    k=min(int(k),min(n for _,n in counts))
    if k<2:
        raise ValueError(f'Need at least 2 development groups per dataset/stratum: {counts}')
    rng=np.random.default_rng(seed);rows=[]
    for ds,d in dev.groupby('dataset',sort=True):
        parts=[d] if ds!='URFD' else [part for _,part in d.groupby('is_fall')]
        for part in parts:
            g=np.array(sorted(part.group.unique()));rng.shuffle(g)
            if len(g)<k:raise ValueError(f'{ds}: need {k} groups in development')
            for fold,gs in enumerate(np.array_split(g,k)):
                rows.extend((ds,x,fold) for x in gs)
    tab=pd.DataFrame(rows,columns=['dataset','group','fold'])
    if tab.duplicated(['dataset','group']).any():raise ValueError('group overlap')
    m=m.merge(tab,on=['dataset','group'],how='left',validate='many_to_one')
    if m.loc[m.split!='test','fold'].isna().any() or m.loc[m.split=='test','fold'].notna().any():raise ValueError('fold assignment')
    m['fold']=m.fold.fillna(-1).astype(int)
    return m

def attach(data,m):
    lookup=m.set_index('video')
    if not set(data['V'])<=set(lookup.index):raise ValueError('cache and manifest disagree')
    rows=lookup.loc[data['V']]
    if not np.array_equal(rows.split.to_numpy(),data['S']) or not np.array_equal(rows.dataset.to_numpy(),data['D']):
        raise ValueError('cache split/dataset mismatch; rerun 08')
    return rows.fold.to_numpy()
