"""Batch audit through the deployment math using the frozen, structure-only inputs."""
from base14 import *
import parent14 as old
from molsol.readouts14 import Readouts,CHANGED,INDEX
from molsol.chemistry import NAMES
from molsol.screen_math import predictions
from threadpoolctl import threadpool_limits
import time
def stack(parts):
    return {k:np.concatenate([q[k] for q in parts]) for k in parts[0]}
def export_panel(kind,lane,engine,holdout=False,calibrated=False):
    rows=old.source(lane,kind)
    assert rows
    legacy=kind in ('legacy','sol')
    screens=kind=='assay'
    pieces=[]
    cold=[]
    if holdout and screens:
        names=load(RES/'groups.json')['cold_rank']
        cold=[dict(np.load(TRIAL/(name+'.npz'))) for name in names]
    start=time.time()
    with threadpool_limits(limits=2):
        for startidx in range(0,len(rows),128):
            rr=rows[startidx:startidx+128]
            x,b,h=old.data(rr,kind)
            sc=[r['scaffold'] for r in rr]
            if kind!='thermal':proj=engine.project(x,b,h)
            batch={}
            if screens:
                assay=engine.assay(x,proj)
                batch.update(assay)
                if cold:
                    z=predictions(proj['features'],x[:,NAMES.index('MolWt')],cold)
                    batch['cold']=z['logits']
                    batch['cold_q']=z['q']
            if not screens or lane!='interval':
                parts=engine.base.components(x,b,h)
                if legacy:
                    side=engine.legacy(parts,sc,proj,CHANGED,calibrated)
                    for end,d in side.items():
                        for name in ('pred','mix','features','near','unseen','previous','gain','secondary','kernel_shift','scale','half','stratum','n'):
                            if name in d:batch[end+'_'+name]=d[name]
                for end in (['water'] if kind=='thermal' else (['auto','buffer','kinetic'] if screens else ['water','auto','buffer','kinetic','intrinsic'])):
                    r=engine.base.readout(parts,sc,end)
                    batch['old_'+end]=r['pred']
                    batch['old_'+end+'_half']=r['half']
                if legacy:
                    from molsol.adaptive import paired_transfer
                    state=load(V13/'support.json')
                    raw=engine.base.readout(parts,sc,'intrinsic')
                    p,s,*_=paired_transfer(x,batch['old_auto'],raw['pred'],raw['scale'],state)
                    batch['old_intrinsic']=p
                    batch['old_intrinsic_half']=s*state['calibration']['selected']
            pieces.append(batch)
            if startidx and startidx%2048==0:print(lane,kind,startidx,'seconds',round(time.time()-start,1),flush=True)
    z=stack(pieces)
    z['keys']=np.array([r['key'] for r in rows])
    if 'auto_previous' in z:
        err=np.max(np.abs(z['auto_previous']-z['old_auto']))
        assert err<.00001,err
    print(lane,kind,len(rows),'seconds',round(time.time()-start,1),flush=True)
    return z
def parent_model():
    return old.init()
def task_masks(rows):
    task=np.array([r['task'] for r in rows])
    return dict(auto=np.isin(task,['water','buffer','solution']),literature=task=='solution',
                buffer=task=='buffer',kinetic=task=='kinetic')
def for_rows(z,rows):
    assert z['keys'].tolist()==[r['key'] for r in rows]
    return z
