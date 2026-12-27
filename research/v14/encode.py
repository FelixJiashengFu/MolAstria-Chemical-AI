"""Bounded-memory coordinate-free feature extraction. No experimental outcomes needed."""
from inventory import *
from split import sha,save,load
import numpy as np
import sys,time,os,gc
from concurrent.futures import ProcessPoolExecutor
BLOCK=384
def describe(s):
    from molsol.chemistry import parse,descriptors,bits
    m,canon,_,_=parse(s)
    if canon!=s:raise ValueError('Input was not canonical')
    d=descriptors(m)
    if not np.isfinite(d).all():raise ValueError('Invalid descriptor')
    return d,bits(m)
def lower_priority():
    try:
        import psutil
        if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
def run(name):
    lower_priority()
    fn=RES/(name+'-index.csv')
    target=C/name;target.mkdir(exist_ok=True)
    index=sha(fn)
    seq=[r['smiles'] for r in lines(fn)]
    n=len(seq)
    assert n>0
    t=time.monotonic()
    def progress(label,k):
        if k%(BLOCK*8)==0 or k+BLOCK>=n:print(name,label,min(k+BLOCK,n),'/',n,'seconds',round(time.monotonic()-t,1),flush=True)
    def done(k,tag):
        meta=target/f'{tag}-{k}.json'
        return meta.exists() and load(meta)['index']==index and sha(meta.with_suffix('.npz'))==load(meta)['sha']
    def put(k,tag,**arr):
        meta=target/f'{tag}-{k}.json'
        f=meta.with_suffix('.npz')
        np.savez(f,**arr)
        save(meta,dict(index=index,sha=sha(f)))
    jobs=int(os.environ.get('MA_WORKERS',3))
    with ProcessPoolExecutor(jobs,initializer=lower_priority) as pool:
        for k in range(0,n,BLOCK):
            if done(k,'d'):continue
            a,b=zip(*pool.map(describe,seq[k:k+BLOCK],chunksize=12))
            put(k,'d',x=np.stack(a),b=np.packbits(np.stack(b),axis=1))
            progress('descriptors',k)
    import torch
    from molsol.graphs import graph,DMPNN,encode
    from molsol.chemistry import parse
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>1000*2**20 else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.18)
    enc=DMPNN.foundation().to(device).eval()
    print('Frozen CheMeleon',device,flush=True)
    for k in range(0,n,BLOCK):
        if done(k,'h'):continue
        items=[graph(parse(s)[0]) for s in seq[k:k+BLOCK]]
        h=encode(enc,items,device,batch_size=32)
        assert np.isfinite(h).all()
        put(k,'h',h=h)
        progress('graph',k)
    for part,col,dt,tag in [('x',121,'f','d'),('b',256,'uint8','d'),('h',2048,'f','h')]:
        dest=target/(part+'.npy')
        arr=np.lib.format.open_memmap(dest,mode='w+',dtype=dt,shape=(n,col))
        for k in range(0,n,BLOCK):
            assert done(k,tag)
            with np.load(target/f'{tag}-{k}.npz',allow_pickle=False) as z:arr[k:k+BLOCK]=z[part]
        arr.flush();del arr
    save(RES/(name+'-features.json'),dict(n=n,index=index,sha={p:sha(target/(p+'.npy')) for p in 'xbh'},device=device,elapsed=time.monotonic()-t))
    print('ready',name,n,time.monotonic()-t,flush=True)
if __name__=='__main__':run(sys.argv[1])
