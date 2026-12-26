"""Guard the fit/selection/calibration/test phases. Use only frozen structural inputs."""
from scan import BASE,APP,OLD
from partition import C,OUT,LOCS,tab,TEST
from molsol.common import load,dump,sha256
from molsol.chemistry import NAMES
import numpy as np,pandas as pd,json,os
from pathlib import Path
TAGS=('water','solution','buffer','intrinsic','kinetic')
WORK=BASE/'candidates'
WORK.mkdir(exist_ok=True)
def check(name='split'):
    info=load(OUT/(name+'.lock.json'))
    for fn,h in info['hashes'].items():
        if sha256(BASE.parent/fn)!=h:raise ValueError('Changed '+fn)
    return info
def seal(name,files,**kw):
    f=OUT/f'{name}.lock.json'
    if f.exists():raise FileExistsError(f)
    dump(f,dict(hashes={p.relative_to(BASE.parent).as_posix():sha256(p) for p in sorted(files)},**kw))
def index():
    df=pd.read_csv(OUT/'partitions.csv',keep_default_na=False,low_memory=False)
    assert np.array_equal(np.arange(len(df)),df.idx)
    return df
def lane(name):
    if name in ('cal','test'):check('decisions')
    if name=='test':check('model')
    df=index()
    df=df[df.split==name].copy()
    y=tab(C/f'{name}_labels.csv').set_index('idx').y
    df['y']=df.idx.map(y)
    if name=='test':
        paired=tab(OLD/'results/paired.csv')
        for p in TEST:
            ii=df.panel==p
            t=paired[paired.panel==p]
            assert np.array_equal(df.loc[ii,'key'],t.key)
            assert np.array_equal(df.loc[ii,'ref'].astype(int),t.id.astype(int))
            df.loc[ii,'y']=t.y.values
    assert np.isfinite(df.y).all()
    return df.reset_index(drop=True)
def arrays(df,parts=('desc','bits','graph')):
    prefix=df.feature.str.split(':',expand=True)
    indices=prefix[1].astype(int).to_numpy()
    out=[]
    for name in parts:
        shape={'desc':len(NAMES),'bits':2048,'graph':2048}[name]
        val=np.empty((len(df),shape),np.uint8 if name=='bits' else np.float32)
        for tag in prefix[0].unique():
            ii=(prefix[0]==tag).to_numpy()
            k=indices[ii]
            if tag=='extra' and name!='graph':
                with np.load(C/'extra2d.npz') as z:
                    val[ii]=z['x'][k] if name=='desc' else np.unpackbits(z['b'][k],axis=1)
            else:
                path=C/'extra_graph.npy' if tag=='extra' else LOCS[tag]/f'{name}.npy'
                mat=np.load(path,mmap_mode='r')
                for j in range(0,len(k),768):val[np.flatnonzero(ii)[j:j+768]]=mat[k[j:j+768]]
                del mat
        assert np.isfinite(val).all()
        out.append(val)
    return tuple(out)
def target(df):return np.array([TAGS.index(t) for t in df.task])
def measure(y,p):
    assert len(p) and np.isfinite(p).all()
    e=p-y
    return dict(n=len(e),mae=float(abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),bias=float(e.mean()))
def devstat(df,mat):
    y=df.y.values
    results={}
    for i,task in enumerate(TAGS):
        ii=(df.task==task).values
        q=measure(y[ii],mat[ii,i])
        low=ii & (y<=-5)
        low_err=abs(mat[low,i]-y[low]).mean() if low.sum()>=8 else q['mae']
        q.update(low=low.sum(),low_mae=float(low_err),score=.86*q['mae']+.18*q['rmse']+.14*float(low_err))
        results[task]=q
    return results
def guard_fit():
    if (OUT/'decisions.lock.json').exists():raise FileExistsError('Choices have been frozen')
    check()
if __name__=='__main__':
    check()
    for n in ('fit','dev'):
        d=lane(n)
        print(d.groupby(['task','rel']).y.agg(['size','mean','median','min','max']).round(2))
        print(d[d.y<=-5].groupby(['task','rel']).size())
        print('rows x features', [x.shape for x in arrays(d)])
