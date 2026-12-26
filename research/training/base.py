"""Snapshot utilities and the single source of indices used by all stages."""
import csv, os, math, shutil, json
from pathlib import Path
import numpy as np
import pandas as pd
from molsol.common import ROOT,CACHE,RESULTS,ART,MODEL_DIR,sha256,load,dump
from molsol.chemistry import NAMES
TUNED=MODEL_DIR/'tuned'
OUT=MODEL_DIR/'v12'
if MODEL_DIR.resolve()!=(ROOT/'.models').resolve() or (ROOT/'research').exists():
    raise RuntimeError('Run only from an isolated experiment. Unset MOLASTRIA_MODEL_DIR before fitting.')
RAW=ROOT/'raw'
AQ=RAW/'v10'
EPA=RAW/'v11'
CH=RAW/'chembl'
ENSEMBLE=load(TUNED/'delta.json')['weights']
W=np.array(list(ENSEMBLE.values()),dtype=float)
assert list(ENSEMBLE)==['hybrid','spatial','fusion','tab3d']
for d in (CACHE,RESULTS,OUT):d.mkdir(parents=True,exist_ok=True)

def check_parent():
    info=load(ROOT/'model-files.json')
    assert len(info)==34
    for f,u in info.items():
        p=MODEL_DIR/f
        if not p.is_file() or p.stat().st_size!=u['size'] or sha256(p)!=u['sha256']:
            raise ValueError('Invalid parent: '+f)
    return {f:d['sha256'] for f,d in info.items()}

def scores(y,p,radius=None):
    y,p=np.asarray(y,'d'),np.asarray(p,'d')
    assert y.shape==p.shape and len(p) and np.isfinite(y).all() and np.isfinite(p).all()
    e=p-y
    a=np.abs(e)
    r=dict(n=len(p),mae=a.mean(),rmse=np.sqrt(np.mean(e*e)),medae=np.median(a),
           bias=e.mean(), r2=1-e@e/np.sum((y-y.mean())**2) if np.ptp(y)>0 else None,
           within05=(a<=.5).mean(),within1=(a<=1).mean(),over2=int((a>2).sum()),p90=np.quantile(a,.90))
    if radius is not None:
        radius=np.asarray(radius,'d')
        assert radius.shape==p.shape and np.isfinite(radius).all() and np.all(radius>0)
        r.update(covered=int((a<=radius).sum()),coverage=(a<=radius).mean(),width=2*radius.mean(),
                 interval_score=np.mean(2*radius+20*np.maximum(a-radius,0)))
    return r

def xy(folder):
    return tuple(np.load(folder/(n+'.npy'),mmap_mode='r',allow_pickle=False) for n in ('desc','bits','graph','monroe'))
def take(x,ii):
    return tuple(a[ii] for a in x)
def cat(*xs):
    return tuple(np.concatenate(a) for a in zip(*xs,strict=True))
def raw(x):
    return np.column_stack((x[0],x[2],x[3])).astype(np.float32,copy=False)
def old_df():
    return pd.read_csv(RESULTS/'history.csv',keep_default_na=False)
def legacy(part):
    o=old_df()
    df=o.loc[o.panel==part].reset_index(drop=True)
    assert len(df)>0 and df.base.nunique()==1
    return df,take(xy(AQ if df.base.iloc[0]=='aq' else EPA),df.id.to_numpy())
def replay():
    a,x=legacy('aq_fit')
    b,z=legacy('epa_learn')
    df=pd.concat([a,b],ignore_index=True)
    assert len(a)==4923 and len(b)==1173
    return df,cat(x,z),np.asarray(df.train_y,dtype='d')
def old_y(panel):
    if panel=='epa_dev' or panel=='epa_cal' or panel=='epa_test':
        return np.load(EPA/(panel[4:]+'_y.npy'))
    d=pd.read_csv(AQ/(panel[3:]+'_targets.csv'))
    assert np.array_equal(legacy(panel)[0].id,d.id)
    return d.logS.to_numpy()
def new_data(part):
    df=pd.read_csv(RESULTS/'split.csv',keep_default_na=False)
    df=df[(df.part==part)&(df.usable)].reset_index(drop=True)
    ii=df.id.to_numpy()
    assert len(df)
    return df,take(xy(CACHE/'new'),ii)
def new_y(part):
    d=pd.read_csv(CACHE/f'{part}_labels.csv')
    dfi=pd.read_csv(RESULTS/'split.csv')
    ix=dfi[(dfi.part==part)&dfi.usable].id.to_numpy()
    return d.set_index('id').loc[ix,'logS'].to_numpy()
def gate_lock(stage):
    doc=load(RESULTS/(stage+'.json'))
    for rel,h in doc['files'].items():
        if sha256(ROOT/rel)!=h:raise RuntimeError('Changed file in '+stage+': '+rel)
    return doc
def freeze(name,files,**other):
    tgt=RESULTS/(name+'.json')
    if tgt.exists():raise FileExistsError(tgt)
    dump(tgt,dict(**other,files={p.relative_to(ROOT).as_posix():sha256(p) for p in files}))
def maximize_similarity(q,b,block=256):
    from molsol.kernel import tanimoto
    bf=b.astype('f')
    return np.concatenate([tanimoto(q[i:i+block].astype('f'),bf).max(1) for i in range(0,len(q),block)])
def get_stats():
    import torch,rdkit,scipy,sklearn,catboost,sys,importlib.metadata as pkg
    return dict(python=sys.version.split()[0],rdkit=rdkit.__version__,pytorch=torch.__version__,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                numpy=np.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,
                catboost=catboost.__version__,pandas=pd.__version__,tabicl=pkg.version('tabicl'))
