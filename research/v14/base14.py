"""Shared input gates for MolAstria 1.4. Inputs remain local."""
from inventory import *
from split import sha,save,load
import numpy as np,os,math
V13=APP/'.models/v13';V14=APP/'.models/v14'
TRIAL=BASE/'trials'
TASKS=('water','solution','buffer','intrinsic','kinetic')
THRESHOLDS=(1.,10.,30.)
def freeze(stem,files,**metadata):
    dest=RES/(stem+'.lock.json')
    if dest.exists():raise FileExistsError(stem)
    paths={p.resolve().relative_to(ROOT.resolve()).as_posix():sha(p) for p in files}
    save(dest,dict(**metadata,files=paths))
def check(stem):
    record=load(RES/(stem+'.lock.json'))
    for path,digest in record['files'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Changed '+path)
    return record
def guard():
    if (RES/'choice.lock.json').is_file():raise RuntimeError('Model choices are frozen.')
    check('inputs')
def read_split(stage):
    if stage in ('test','external'):check('final')
    if stage in ('prob','interval','cal'):check('choice')
    if stage=='interval':check('probability')
def assay_rows(stage):
    read_split(stage)
    q=[r for r in lines(RES/'assay-index.csv') if r['part']==stage]
    labs=list(lines(C/f'{stage}_assay.csv'))
    assert [z['idx'] for z in q]==[s['idx'] for s in labs]
    for r,l in zip(q,labs):r.update(l)
    return q
def assay_labels(rows):
    # 1 µg/mL = 1 mg/L. Q is a bounded operational index in log10 micromolar.
    mass=np.array([float(r['mg_L']) for r in rows])
    mw=np.array([float(r['mw']) for r in rows])
    rel=np.array([{'=':0,'>':1,'<':-1}[r['relation']] for r in rows])
    lower=np.array(THRESHOLDS)[None,:]
    known=((rel[:,None]==0) | ((rel[:,None]>0)&(mass[:,None]>=lower)) | ((rel[:,None]<0)&(mass[:,None]<=lower)))
    y=np.where(known,(mass[:,None]>=lower)&(rel[:,None]!=-1),-1.)
    um=mass*1000/mw
    q=np.log10(np.clip(um,3,140))
    valid=(rel==0)|((rel==1)&(um>=140))|((rel==-1)&(um<=3))
    # Margin > 150 µM is beyond the upper quantification region. Do not grade such events.
    applicable=(lower*1000/mw[:,None]<=150.)&(lower*1000/mw[:,None]>=.1)
    y=np.where(applicable,y,-1.)
    return q.astype('f'),valid,y.astype('f'),mw.astype('f')
def axy(index,name='assay'):
    out=[]
    idx=np.array(index,dtype=int)
    for k in 'xbh':
        path=C/name/(k+'.npy')
        a=np.load(path,mmap_mode='r',allow_pickle=False)
        result=a[idx]
        out.append(np.unpackbits(result,axis=1) if k=='b' else result)
        del a
    return tuple(out)
def history(part):
    read_split(part)
    df=[r for r in lines(OLD/'results/partitions.csv') if r['split']==part]
    y={r['idx']:float(r['y']) for r in lines(OLD/'cache'/f'{part}_labels.csv')}
    for r in df:r['y']=y[r['idx']]
    return df
def prev_matrix(rows):
    folders={'aq':RAW/'v10','epa':RAW/'v11','chem':ROOT/'MolAstria-1.2/cache/new'}
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):
        group,j=r['feature'].split(':')
        groups[group].append((i,int(j)))
    out=[]
    for col,size in [('desc',121),('bits',2048),('graph',2048)]:
        result=np.empty((len(rows),size),np.uint8 if col=='bits' else 'f')
        for key,pairs in groups.items():
            if key=='sol':
                name={'desc':'x','bits':'b','graph':'h'}[col]; a=np.load(C/'sol'/(name+'.npy'),mmap_mode='r')
            elif key=='extra':
                if col=='graph':a=np.load(OLD/'cache/extra_graph.npy',mmap_mode='r')
                else:
                    with np.load(OLD/'cache/extra2d.npz') as z:a=z['b' if col=='bits' else 'x']
            else:a=np.load(folders[key]/(col+'.npy'),mmap_mode='r')
            for base in range(0,len(pairs),768):
                i,j=map(list,zip(*pairs[base:base+768]))
                z=a[j]
                result[i]=np.unpackbits(z,axis=1) if col=='bits' and z.shape[1]==256 else z
            del a
        out.append(result)
    return tuple(out)
def test_stage():
    import psutil
    print('Available RAM MB',psutil.virtual_memory().available//2**20)
    for lane in ('fit','dev'):
        q=assay_rows(lane)
        y,valid,a,mw=assay_labels(q)
        print(lane,len(q),'continuous estimable',int(valid.sum()),'threshold counts',[(int((col==0).sum()),int((col==1).sum())) for col in a.T])
if __name__=='__main__':test_stage()
