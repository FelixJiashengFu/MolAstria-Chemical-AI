"""Reproduce the released reference on the same fresh molecules without loading outcomes."""
from data import *
from control_geometry import OUT as GEO
from research.training.features import read_chunk
import time,gc,sys
from threadpoolctl import threadpool_limits
def reference_v12():
    from molsol.spatial import encode,load_model
    from molsol.predict import Predictor
    import torch
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.69)
    t=time.time()
    fingerprint=sha256(OUT/'partitions.csv')
    cache=C/'controls3d.npz'
    if not cache.exists():
        model=load_model(device)
        ids=[];vecs=[]
        for p in sorted(GEO.glob('*.npz')):
            proof=load(p.with_suffix('.json'))
            assert proof['sha']==sha256(p) and proof['index']==fingerprint
            idx,geos,_,_=read_chunk(p)
            r=encode(model,geos,device)
            ids+=idx
            vecs.append(r)
        assert len(ids)==len(set(ids))
        np.savez(cache,index=np.array(fingerprint),ids=ids,monroe=np.vstack(vecs))
        del model,vecs
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    a=np.load(cache)
    assert str(a['index'])==fingerprint
    idx=a['ids']
    r=a['monroe']
    df=index().loc[idx].reset_index(drop=True)
    assert df.panel.isin(['kin_recent','biogen','chembl_s0','bound_recent']).all()
    assert np.isfinite(r).all()
    print('3D controls',len(df),round(time.time()-t,1))
    model=Predictor(device=device,continuation='1.2')
    # Released 1.2 uses exactly g=1, so parent context cancels from mean and scale.
    # Use a zero parent placeholder to avoid 16 redundant 1.1 inference passes.
    assert model.ext.config['gate']['floor']==1
    from enhanced.engine import compact_meta
    from molsol.stack import predict_stack
    from enhanced.engine import quantile_for
    files=[]
    for k in range(0,len(df),500):
        q=df.iloc[k:k+500]
        p=C/f'control-{k}.csv'
        if not p.exists():
            d,b,h=arrays(q)
            out=model.ext.evaluate_with_info(d,b,h,r[k:k+len(q)],previous=np.zeros((len(q),4)))
            assert (out['gate']==1).all()
            c=compact_meta(model.meta['models']['precision'])
            z,sigma=predict_stack(d,out['similarity'],out['values'][:,:3],c,model.cat('scale_precision'))
            half=np.clip(sigma,.25,2.25)*quantile_for(out['source_margin'],model.ext.meta['compact_quantiles'])
            pd.DataFrame(dict(idx=q.idx,key=q.key,v12=out['mu'],half12=out['half'],compact=z,compact_half=half)).to_csv(p,index=False)
        assert np.array_equal(tab(p).key,q.key)
        files.append(p)
        print('1.2',k+len(q),len(df),'elapsed',round(time.time()-t,1),flush=True)
        if device=='cuda':torch.cuda.empty_cache()
    pd.concat([tab(p) for p in files]).to_csv(C/'reference12.csv',index=False)
def fast():
    """1.0 historically labelled fast, still the same in 1.2."""
    from molsol.predict import Predictor
    from molsol.stack import predict_stack
    from molsol.graphs import graph
    from molsol.chemistry import parse
    from molsol.kernel import tanimoto
    import torch
    df=index()
    df=df[df.split=='test']
    model=Predictor(device='auto',continuation=False)
    t=time.time()
    files=[]
    for k in range(0,len(df),256):
        q=df.iloc[k:k+256]
        p=C/f'fast-{k}.csv'
        if not p.exists():
            d,b=arrays(q,('desc','bits'))
            gs=[graph(parse(s)[0]) for s in q.smiles]
            values=model.components(d,b,gs,None,'fast')
            sim=tanimoto(b.astype('f'),model.ref[1].astype('f')).max(1)
            meta=model.meta['models']['fast']
            mu,sigma=predict_stack(d,sim,values,meta,model.cat('scale_fast'))
            half=sigma*meta['scale_quantile']['selected']
            pd.DataFrame(dict(idx=q.idx,key=q.key,fast=mu,fast_half=half)).to_csv(p,index=False)
        assert np.array_equal(tab(p).key,q.key)
        files.append(p)
        if k%1024==0: print('fast',k+len(q),len(df),'elapsed',round(time.time()-t,1),flush=True)
    pd.concat([tab(p) for p in files]).to_csv(C/'reference10.csv',index=False)
if __name__=='__main__':
    check()
    with threadpool_limits(4):{'v12':reference_v12,'fast':fast}[sys.argv[1]]()
