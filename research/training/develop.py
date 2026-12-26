"""Materialize only development forecasts prior to choosing augmentation and calibration."""
import sys,time,gc
from threadpoolctl import threadpool_limits
from .base import *
from .panels import DEV,CAL,truth,get_set,frozen
from enhanced.engine import (augmented_context,margin,subtrees,pair_similarity,reference_views,kernel_views,
                             combine_parts,weighted_scale,quantile_for)
from molsol.predict import Predictor
from molsol.stack import predict_stack
from second.shared import context_features,branch_predict
from second.continue_train import load_continued
import torch

OLD=('units','robust','smooth')
EXT=('joint','domain','domain_smooth')
HEADS=('transfer','relative','conservative','long')
EST=8
def run(lane):
    gate_lock('split.lock')
    calibration=lane=='cal'
    if (RESULTS/'model.lock.json').exists():raise RuntimeError('Locked')
    if calibration:
        gate_lock('decision.lock')
        config=load(RESULTS/'selection.json')['config']
        choices=set([config['original_kernel'],config['extended_kernel']])-{'original'}
        networks=config['networks']
    else:
        if (RESULTS/'decision.lock.json').exists():raise RuntimeError('Decision already frozen')
        from .refine import run as refine
        refine()
        choices=set(OLD+EXT)
        networks=HEADS
    loc=OUT if calibration else CACHE
    params={k:dict(np.load(loc/f'kernel_{k}.npz')) for k in sorted(choices)}
    host=Predictor(continuation='1.1')
    previous=host.ext
    dev=host.device
    extra=dict(np.load(OUT/'extension.npz'))
    mats=reference_views(previous,extra)
    b1=np.unpackbits(extra['b'],axis=1)
    items={}
    for k in (CAL if calibration else DEV):
        df,x=get_set(k)
        d,b,h,r=x
        p=dict(old=frozen(k)['values'])
        p['margin']=margin(d,h,r)
        p['sim0'],p['sim1']=pair_similarity(b,previous.all_bits,b1)
        p['trees']=subtrees(d,b)
        p.update(kernel_views(previous.state,*mats,d,b,r,params))
        a=raw(x)
        for name in networks:
            folder=(OUT if calibration else CACHE/'neural')/name
            models=[load_continued(seed,'gated',dev,folder) for seed in (97,347)]
            p['nn_'+name]=branch_predict(models,a,dev)
            del models
        items[k]=p
        print(k,'base & new components',len(df),flush=True)
        del x,a,d,b,h,r
    del mats
    gc.collect()
    clf,ctx=augmented_context(dev,extra,EST)
    print('TabICLv2',dev,EST,len(previous.index)+len(b1),flush=True)
    for k,p in items.items():
        d,_,h,r=get_set(k)[1]
        z=context_features(d,h,r,ctx)
        nums=[]
        batch=1024 if calibration else 384
        for i in range(0,len(z),batch):
            nums.append(clf.predict(z[i:i+batch]))
            print('context',k,min(i+batch,len(z)),flush=True)
        p['context']=np.concatenate(nums)
        for name,v in p.items():
            if not np.isfinite(v).all():raise ValueError(name)
        np.savez(CACHE/f'parts_{k}.npz',**p)
    print('peak',torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0,flush=True)
    dump(RESULTS/f'context_{lane}.json',dict(inputs=len(previous.index)+len(b1),estimators=EST,device=dev,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0))
if __name__=='__main__':
    with threadpool_limits(5):run(sys.argv[1])
