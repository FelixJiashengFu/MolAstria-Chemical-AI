"""Cache only structure-derived features. No test labels are supplied to an encoder."""
from scan import BASE,OLD,APP,read
from molsol.chemistry import parse,bits,descriptors
from molsol.common import sha256,dump,load
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import os,sys,time
def payload(s):
    try:
        mol,sc,*_=parse(s)
        assert sc==s
        x=descriptors(mol)
        if np.isfinite(x).all(): return x,bits(mol)
    except (RuntimeError,ValueError,OverflowError):pass
    return None

def selection():
    known={r['smiles'] for r in read(OLD/'results/history.csv')}
    known.update(r['smiles'] for r in read(OLD/'results/split.csv') if r['usable']=='True')
    potential={r['smiles'] for file in ('extra','biogen') for r in read(BASE/'cache'/f'{file}.csv') if r['route'] in ('new','reserved_scaffold')}
    return sorted(potential-known)

def main():
    t=time.time()
    ss=selection()
    fn=BASE/'cache/extra2d.npz'
    print('New graph candidates',len(ss),flush=True)
    if not fn.exists():
        with ProcessPoolExecutor(4) as pool:result=list(pool.map(payload,ss,chunksize=6))
        ok=[i for i,d in enumerate(result) if d is not None]
        if len(ok)!=len(ss):print('Failures',len(ss)-len(ok))
        d,b=zip(*(result[i] for i in ok))
        np.savez(fn,smiles=np.array([ss[i] for i in ok]),x=np.array(d),b=np.packbits(np.array(b),axis=1))
        print('New descriptors',len(ok),round(time.time()-t,1),flush=True)
    if (BASE/'cache/extra_graph.npy').exists():return
    from molsol.graphs import graph,encode,DMPNN
    import torch
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.42)
    model=DMPNN.foundation().eval().to(device)
    smiles=np.load(fn)['smiles'].tolist()
    result=np.zeros((len(smiles),2048),np.float32)
    for k in range(0,len(smiles),192):
        gs=[graph(parse(s)[0]) for s in smiles[k:k+192]]
        result[k:k+len(gs)]=encode(model,gs,device,32)
        if k%960==0:print('Graphs',k,len(smiles),device,round(time.time()-t,1))
    assert np.isfinite(result).all()
    np.save(BASE/'cache/extra_graph.npy',result)
    print('New graphs complete',len(result),round(time.time()-t,1))
if __name__=='__main__':main()
