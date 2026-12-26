"""Resumable chemistry and frozen-encoder features, no access to measurements."""
import time,os,csv,math,sys
from concurrent.futures import ProcessPoolExecutor
from molsol.common import CACHE,RESULTS,MODEL_DIR,load,dump,sha256,ROOT
from molsol.chemistry import parse,descriptors,bits,NAMES
from molsol.spatial import geometry,FIELDS
import numpy as np
DIR=CACHE/'new'
GEO=DIR/'geom'
PLAN=RESULTS/'planned.csv'
CHUNK=128
def payload(row):
    idx,s=row
    try:
        m,c,_,_=parse(s)
        assert c==s
        d,b=descriptors(m),bits(m)
        if not np.isfinite(d).all():raise ValueError('nonfinite_descriptors')
        xyz,ff,status,seed=geometry(c)
        if status!=0:raise ValueError('forcefield_not_converged')
        return (d,b,xyz),dict(id=idx,forcefield=ff,seed=seed,error='')
    except (ValueError,RuntimeError,OverflowError) as e:
        return None,dict(id=idx,forcefield='',seed=0,error=str(e)[:120])

def table():
    with PLAN.open(encoding='utf8') as fp:rows=list(csv.DictReader(fp))
    assert all(i==int(r['id']) for i,r in enumerate(rows))
    assert load(RESULTS/'curation.json')['plan']==sha256(PLAN)
    return rows

def build():
    if (RESULTS/'split.lock.json').exists():raise RuntimeError('Feature set already finalized')
    workers=int(os.environ.get('MOLASTRIA_WORKERS',3))
    GEO.mkdir(exist_ok=True,parents=True)
    rows=table()
    t=time.monotonic()
    records=[]
    ph=sha256(PLAN)
    print('Geometry',len(rows),'workers',workers,flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for begin in range(0,len(rows),CHUNK):
            fn=GEO/f'{begin:06d}.npz'
            j=fn.with_suffix('.json')
            if fn.exists() and j.exists() and load(j)['plan']==ph and load(j)['sha']==sha256(fn):
                records.extend(load(j)['records'])
                continue
            jobs=[(i,rows[i]['smiles']) for i in range(begin,min(begin+CHUNK,len(rows)))]
            items=list(pool.map(payload,jobs,chunksize=2))
            arr=[(v[0],v[1],v[2],r['id']) for v,r in items if v is not None]
            report=[r for _,r in items]
            records.extend(report)
            arrays={k:np.concatenate([g[k] for _,_,g,_ in arr],axis=1 if k=='edge_index' else 0) for k in FIELDS}
            arrays['sizes']=np.array([[i,len(g['node_float']),len(g['edge_codes'])] for _,_,g,i in arr])
            arrays['desc']=np.asarray([d for d,b,g,i in arr],dtype='f')
            arrays['bits']=np.packbits(np.array([b for d,b,g,i in arr]),axis=1)
            np.savez(fn,**arrays)
            dump(j,dict(plan=ph,records=report,sha=sha256(fn)))
            print('prepared',begin+len(jobs),'of',len(rows),'failed in batch',len(jobs)-len(arr),'seconds',round(time.monotonic()-t,1),flush=True)
    assert len(records)==len(rows)
    with (RESULTS/'geometry.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('Total failed',sum(bool(r['error']) for r in records))
def read_chunk(fn):
    with np.load(fn) as z:
        a={k:z[k] for k in FIELDS}
        u,w=0,0
        batch=[];ids=[]
        for i,n,e in z['sizes']:
            g={k:a[k][u:u+n] for k in ('node_float','node_codes','pos_rdkit')}
            g['edge_codes']=a['edge_codes'][w:w+e]
            g['edge_index']=a['edge_index'][:,w:w+e]
            batch.append(g); ids.append(int(i))
            u+=n;w+=e
        return ids,batch,z['desc'],np.unpackbits(z['bits'],axis=1)

def encode_all():
    from molsol.graphs import graph,encode,DMPNN
    from molsol.spatial import encode as embed,load_model
    import torch
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.54)
    ph=sha256(PLAN);rows=table()
    if (RESULTS/'split.lock.json').exists():raise RuntimeError('Feature set already finalized')
    geo=load_model(device)
    chem=DMPNN.foundation().eval().to(device)
    t0=time.monotonic()
    for i in range(0,len(rows),CHUNK):
        fn=GEO/f'{i:06d}.npz'
        meta=load(fn.with_suffix('.json'))
        assert meta['plan']==ph and meta['sha']==sha256(fn)
        dst=GEO/f'encoded_{i:06d}.npz'
        proof=dst.with_suffix('.json')
        if dst.exists() and proof.exists() and load(proof)==dict(geom=meta['sha'],sha=sha256(dst)):continue
        ii,batch,d,b=read_chunk(fn)
        mols=[graph(parse(rows[k]['smiles'])[0]) for k in ii]
        h=encode(chem,mols,device,batch_size=32)
        r=embed(geo,batch,device)
        assert np.isfinite(h).all() and np.isfinite(r).all()
        np.savez(dst,graph=h,monroe=r)
        dump(proof,dict(geom=meta['sha'],sha=sha256(dst)))
        if i%512==0:print('Encoded',i+len(ii),len(rows),device,'seconds',round(time.monotonic()-t0,1),flush=True)
    print('Finished',device,flush=True)

def assemble():
    from .base import freeze,old_df,check_parent,CH,RAW
    from rdkit import rdBase
    import pandas as pd
    check_parent()
    assert not (RESULTS/'split.lock.json').exists()
    rows=table()
    n=len(rows)
    files=[RESULTS/k for k in ['history.csv','planned.csv','geometry.csv','water_audit.json','curation.json','assays.json','parent_audit.json']]
    files.extend([ROOT/'PROTOCOL.md',CH/'manifest.json',RAW/'parents.lock.json',ROOT/'model-files.json'])
    names={'desc':(len(NAMES),'f'),'bits':(2048,'uint8'),'graph':(2048,'f'),'monroe':(720,'f')}
    maps={}
    for name,(dim,dt) in names.items():
        f=DIR/(name+'.npy')
        maps[name]=np.lib.format.open_memmap(f,mode='w+',dtype=dt,shape=(n,dim))
        files.append(f)
    valid=np.zeros(n,dtype=bool)
    for i in range(0,n,CHUNK):
        fn=GEO/f'{i:06d}.npz'
        dst=GEO/f'encoded_{i:06d}.npz'
        m=load(fn.with_suffix('.json'))
        assert m['plan']==sha256(PLAN) and m['sha']==sha256(fn)
        assert load(dst.with_suffix('.json'))==dict(geom=m['sha'],sha=sha256(dst))
        ii,_,d,b=read_chunk(fn)
        valid[ii]=True
        maps['desc'][ii]=d;maps['bits'][ii]=b
        with np.load(dst) as z:
            for k in ('graph','monroe'):maps[k][ii]=z[k]
    for a in maps.values():a.flush()
    d=pd.read_csv(PLAN,keep_default_na=False)
    audit=pd.read_csv(RESULTS/'geometry.csv',keep_default_na=False)
    assert np.array_equal(valid,audit.error=='') and np.array_equal(d.id,audit.id)
    d['usable']=valid
    d['error']=audit.error
    d.to_csv(RESULTS/'split.csv',index=False)
    files.extend([RESULTS/'split.csv',*(CACHE/(p+'_labels.csv') for p in sorted(d.part.unique()))])
    hist=old_df()
    h=hist[hist.panel.isin(['aq_fit','epa_learn'])]
    tr=d[(d.part=='train') & valid]
    assert not set(hist.key)&set(d.key) and not set(hist.taut)&set(d.taut)
    assert d.key.is_unique and d.taut.is_unique
    seen=set(h.scaffold)|set(tr.scaffold)
    assert set(hist.loc[hist.novel,'scaffold']).isdisjoint(seen)
    assert not set(d[(d.part!='train') & ~d.old_scaffold].scaffold)&seen
    assert set('|'.join(tr.docs).split('|')).isdisjoint(set('|'.join(d[d.part=='recent'].docs).split('|')))
    summary={p:dict(n=len(g),usable=int(g.usable.sum()),new_scaffold_molecules=int((g.usable & ~g.scaffold.isin(seen)).sum()),
                    scaffolds=g[g.usable].scaffold.nunique(),channel=g[g.usable].channel.value_counts().to_dict())
             for p,g in d.groupby('part')}
    print(summary,flush=True)
    freeze('split.lock',files,summary=summary,rdkit=rdBase.rdkitVersion,history=len(h),total_training=len(h)+len(tr))
if __name__=='__main__':
    if sys.argv[1]=='geometry':build()
    elif sys.argv[1]=='encode':encode_all()
    elif sys.argv[1]=='lock':assemble()
    else:raise ValueError(sys.argv[1])
