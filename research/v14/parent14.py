"""Cached evaluation of the shipped 1.3 controls. Never used to refit a parent."""
from base14 import *
import time
ENDS=('water','auto','buffer','intrinsic','kinetic')
def source(lane,kind):
    read_split(lane)
    if kind in ('sol','thermal','assay'):
        return [r for r in lines(RES/f'{kind}-index.csv') if r.get('part','test')==lane]
    if kind=='legacy':
        return [r for r in lines(OLD/'results/partitions.csv') if r['split']==lane]
    raise KeyError(kind)
def data(rows,kind):
    if kind=='legacy':return prev_matrix(rows)
    return axy([r['idx'] for r in rows],kind)
def init():
    from molsol.endpoints import Ensemble
    import torch
    torch.set_num_threads(2)
    return Ensemble(V13,load(V13/'model.json'),'cpu')
def reference(model,x,b,h,sc):
    from molsol.adaptive import paired_transfer
    parts=model.components(x,b,h)
    allheads=[model.readout(parts,sc,e) for e in ENDS]
    z={k:np.column_stack([o[k] for o in allheads]) for k in ('pred','half','scale','near','unseen')}
    z['mix']=allheads[1]['mix']
    guard=load(V13/'support.json')
    assert guard['enabled']
    y,s,w,proxy,corr=paired_transfer(x,z['pred'][:,1],z['pred'][:,3],z['scale'][:,3],guard)
    z['direct']=z['pred'][:,3].copy()
    z['support']=w
    z['pred'][:,3]=y
    z['half'][:,3]=s*guard['calibration']['selected']
    z['scale'][:,3]=s
    return z
def get(kind,lane):
    path=C/(kind+'-'+lane+'-1.3.npz')
    rows=source(lane,kind)
    z=dict(np.load(path,allow_pickle=False))
    assert z.pop('keys').tolist()==[r['key'] for r in rows]
    return z
def build(panels):
    from threadpoolctl import threadpool_limits
    model=None
    check('inputs')
    for panel in panels:
        kind,lane=panel.split(':')
        path=C/(kind+'-'+lane+'-1.3.npz')
        if path.exists():get(kind,lane);continue
        rows=source(lane,kind)
        if model is None:model=init()
        bank=collections.defaultdict(list)
        t=time.time()
        with threadpool_limits(limits=2):
            for first in range(0,len(rows),128):
                rr=rows[first:first+128]
                z=reference(model,*data(rr,kind),[r['scaffold'] for r in rr])
                for k,v in z.items():bank[k].append(v)
                if first%1024==0:print('1.3',kind,lane,first,'/',len(rows),round(time.time()-t,2),flush=True)
        np.savez(path,keys=np.array([r['key'] for r in rows]),**{k:np.concatenate(v) for k,v in bank.items()})
        get(kind,lane)
        print('1.3 complete',panel,round(time.time()-t,2))
if __name__=='__main__':build(sys.argv[1:])
