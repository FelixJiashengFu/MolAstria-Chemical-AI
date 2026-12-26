"""Use disjoint development and calibration lanes. Test scores require a frozen model."""
from .base import *
from threadpoolctl import threadpool_limits
from molsol.stack import predict_stack
DEV=('epa_dev','dev')
CAL=('epa_cal','cal')
TEST=('epa_test','recent','az','water','aq_test','aq_ochem','aq_bigsol','aq_cbio')
def get_set(k):
    if k in TEST:gate_lock('model.lock')
    if k in CAL:gate_lock('decision.lock')
    if k.startswith(('epa_','aq_')):return legacy(k)
    return new_data(k)
def truth(k):
    if k in TEST:gate_lock('model.lock')
    if k in CAL:gate_lock('decision.lock')
    if k.startswith(('epa_','aq_')):return old_y(k)
    return new_y(k)
def baseline(m,k,x):
    from second.shared import context_features
    v=m.ext
    d,b,h,r=x
    # Recompute all four 1.1 components from the public snapshot, including TabICL.
    mat=[]
    batch=384 if k in DEV else 1024
    for i in range(0,len(d),batch):
        mat.append(v.evaluate(*take(x,slice(i,i+batch))))
        print('v1.1',k,min(i+batch,len(d)),len(d),flush=True)
    val=np.vstack(mat)
    sim=maximize_similarity(b,v.all_bits)
    meta=m.meta['models']['precision']
    mean,scale=predict_stack(d,sim,val,meta,m.cat('scale_precision'))
    return dict(values=val,similarity=sim,mu=mean,sigma=scale,half=scale*meta['scale_quantile']['selected'])

def frozen(k):
    fn=CACHE/('old_'+k+'.npz')
    with np.load(fn) as z:
        return {p:z[p] for p in z.files}

def prepare_prior(panels):
    from molsol.predict import Predictor
    import torch
    gate_lock('split.lock')
    check_parent()
    model=Predictor(continuation='1.1')
    print('1.1 prior',model.device,flush=True)
    with threadpool_limits(5):
        for k in panels:
            fn=CACHE/('old_'+k+'.npz')
            proof=fn.with_suffix('.json')
            data,x=get_set(k)
            meta=dict(keys_hash=__import__('hashlib').sha256('\n'.join(data.key).encode()).hexdigest(),
                      split=sha256(RESULTS/'split.lock.json'),parent=sha256(ROOT/'model-files.json'))
            if fn.is_file() and proof.is_file() and load(proof)==dict(**meta,output=sha256(fn)):continue
            rec=baseline(model,k,x)
            diff=None
            if k.startswith('epa_'):
                old=np.load(EPA/'forecast.npz')['values'][data.id]
                diff=np.abs(old-rec['values']).max(0)
                print(k,'max difference from archive:',diff,flush=True)
                assert np.max(diff[:3])<.0015
            np.savez(fn,**rec)
            dump(proof,dict(**meta,output=sha256(fn)))
            if k in DEV:print(k,'v1.1',scores(truth(k),rec['mu'],rec['half']),flush=True)
            if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':
    import sys
    prepare_prior({'dev':DEV,'cal':CAL,'test':TEST}[sys.argv[1]])
