"""Load the 1.1 model plus its 1.2 continuation. No source/assay metadata is a model input."""
import csv
from pathlib import Path
import numpy as np
import torch
from molsol.common import MODEL_DIR, ART, SEED, load, sha256
from molsol.kernel import mixed,represent,prior,tanimoto
from molsol.modern import ICL,ICLHASH
from molsol.platform_utils import is_apple_silicon,recommended_cpu_threads
from molsol.predict import archive
from molsol.stack import predict_stack
from second.engine import State as Previous
from second.continue_train import load_continued
from second.shared import branch_predict,context_features,W

V12=MODEL_DIR/'v12'
TUNED=MODEL_DIR/'tuned'
def logistic(t):
    return 1./(1.+np.exp(-np.clip(t,-32.,32.)))
def route(margin,sim0,sim1,config):
    # The two reference banks are separated by training generation.
    val=np.clip(margin,-6.,6.)*config['slope'] + config['analog']*(sim1-sim0) + config['offset']
    return config['floor']+(1-config['floor'])*logistic(val)
def mix(base,update,g):
    return base+(update-base)*g[:,None]

def combine_parts(p,c):
    anchor=p['old'].copy()
    anchor[:,1]=p['kernel_'+c['original_kernel']] if c['original_kernel']!='original' else anchor[:,1]
    columns=[p['trees'],p['kernel_'+c['extended_kernel']],
             np.mean([p['nn_'+k] for k in c['networks']],axis=0)]
    if anchor.shape[1]==4:columns.append(p['context'])
    extra=np.column_stack(columns)
    g=route(p['margin'],p['sim0'],p['sim1'],c['gate'])
    return mix(anchor,extra,g),g,extra,anchor

def quantile_for(source_margin,calibration):
    return np.where(source_margin>=0,calibration['transfer']['selected'],calibration['legacy']['selected'])

def weighted_scale(sigma,values,old,extra,g):
    # A smooth disagreement term does not change the target mean.
    weights=np.array(list(W.values()))[:values.shape[1]]
    if len(weights)==3:weights=weights/weights.sum()
    delta=abs((extra-old)@weights)
    return np.clip(sigma+.12*delta*np.sqrt(g*(1-g)),.25,2.25)

def compact_meta(meta):
    a=list(meta['weights'].items())[:3]
    total=sum(w for _,w in a)
    return dict(meta,weights={k:w/total for k,w in a})

def augmented_context(device,extra,n_estimators):
    from tabicl import TabICLRegressor
    if sha256(ICL)!=ICLHASH:raise ValueError('Invalid TabICL checkpoint')
    state=archive('tab3d')
    with np.load(TUNED/'context_extension.npz') as v:
        tx=np.vstack([state['tx'],v['x'],extra['tx']])
        ty=np.concatenate([state['ty'],v['y'],extra['ty']])
    model=TabICLRegressor(n_estimators=n_estimators,batch_size=1,device=device,
              allow_auto_download=False,model_path=str(ICL),use_amp=False,use_fa3=False,
              n_jobs=recommended_cpu_threads() if is_apple_silicon() else 4,random_state=SEED,offload_mode='auto')
    model.fit(tx,ty)
    return model,state

def subtrees(x,b,path=V12):
    from catboost import CatBoostRegressor
    d=np.column_stack((x,b[:,load(ART/'hybrid_bits.json')]))
    return np.mean([CatBoostRegressor().load_model(str(path/f'hybrid_{seed}.cbm')).predict(d,thread_count=4) for seed in (7,71)],0)
def margin(x,h,r,path=V12):
    from catboost import CatBoostClassifier
    ctx=archive('tab3d')
    z=context_features(x,h,r,ctx)
    return CatBoostClassifier().load_model(str(path/'structure.cbm')).predict(z,prediction_type='RawFormulaVal',thread_count=4)
def pair_similarity(b,b0,b1):
    res=[]
    for i in range(0,len(b),160):
        bf=b[i:i+160].astype('f')
        res.append(np.column_stack((tanimoto(bf,b0.astype('f')).max(1),tanimoto(bf,b1.astype('f')).max(1))))
    return np.vstack(res).T
def kernel_views(state,r0,r1,d,b,r,params):
    """Evaluate several updated duals with one call to the shared chemical kernel."""
    n0=len(r0[0])
    cols=[]
    for name,c in params.items():
        a=c['alpha'].astype('d',copy=True)
        if len(a)==n0:a=np.r_[a,np.zeros(len(r1[0]))]
        assert len(a)==n0+len(r1[0])
        a[n0:]*=1+float(c['factor'])
        cols.append(a)
    co=np.column_stack(cols)
    outputs=[]
    for i in range(0,len(d),180):
        j=slice(i,i+180)
        q=represent(d[j],b[j],r[j],state)
        pred=prior(d[j])@state['beta']
        outputs.append(pred[:,None]+mixed(q,r0)@co[:n0]+mixed(q,r1)@co[n0:])
    return {'kernel_'+k:v for k,v in zip(params,np.vstack(outputs).T)}

def reference_views(previous,extra):
    s=previous.state
    a=previous.host
    ref=(np.vstack([a.ref[0],s['extra_x']]),previous.all_bits,
         np.vstack([archive('spatial')['h3'],s['extra_h']]))
    old=represent(*ref,s)
    add=represent(extra['x'],np.unpackbits(extra['b'],axis=1),extra['h3'],s)
    return old,add

class State:
    def __init__(self,host):
        self.host=host
        self.device=host.device
        self.context_device=host.tabicl_device
        self.parent=Previous(host)
        self.meta=load(V12/'model.json')
        self.config=self.meta['config']
        if self.meta['weights']!=W or self.meta['parent']!=sha256(TUNED/'delta.json'):
            raise ValueError('Wrong parent for MolAstria 1.2.')
        for name,h in self.meta['sha256'].items():
            if sha256(V12/name)!=h:raise ValueError('Corrupt model file: '+name)
        self.extra=dict(np.load(V12/'extension.npz'))
        self.b1=np.unpackbits(self.extra['b'],axis=1)
        self.all_bits=np.vstack([self.parent.all_bits,self.b1])
        with (V12/'records.csv').open(encoding='utf8',newline='') as fp:
            self.index=self.parent.index+list(csv.DictReader(fp))
        self.keys={r['key'] for r in self.index}
        self.scaffolds={r['scaffold'] for r in self.index}
        assert len(self.keys)==len(self.index)==len(self.all_bits)==self.meta['n_train']
    def neural(self,d,h,r,tag):
        def load_models():
            return [load_continued(s,'gated',self.device,V12/tag) for s in (97,347)]
        models=self.host.cached('v12_nn_'+tag,load_models)
        return branch_predict(models,np.column_stack([d,h,r]),self.device)
    def partial(self,d,b,h,r,previous=None,compact=False):
        p={}
        if previous is not None:p['old']=previous[:,:3] if compact else previous
        elif compact:p['old']=np.column_stack(self.parent.blocks(d,b,h,r))
        else:p['old']=self.parent.evaluate(d,b,h,r)
        p['margin']=margin(d,h,r)
        p['sim0'],p['sim1']=pair_similarity(b,self.parent.all_bits,self.b1)
        p['trees']=subtrees(d,b)
        reps=self.host.cached('v12_repr',lambda:reference_views(self.parent,self.extra))
        params={k:dict(np.load(V12/f'kernel_{k}.npz')) for k in [self.config['original_kernel'],self.config['extended_kernel']] if k!='original'}
        p.update(kernel_views(self.parent.state,*reps,d,b,r,params))
        for tag in self.config['networks']:
            p['nn_'+tag]=self.neural(d,h,r,tag)
        if not compact:
            model,ctx=self.host.cached('v12_tabicl',lambda:augmented_context(self.context_device,self.extra,self.config['estimators']))
            p['context']=model.predict(context_features(d,h,r,ctx))
        return p
    def measure(self,d,values,g,extra,anchor,sim,source_margin):
        meta=self.host.meta['models']['precision']
        compact=values.shape[1]==3
        y,s=predict_stack(d,sim,values,compact_meta(meta) if compact else meta,self.host.cat('scale_precision'))
        s=weighted_scale(s,values,anchor,extra,g)
        half=s*quantile_for(source_margin,self.meta['compact_quantiles' if compact else 'quantiles'])
        return y,s,half
    def evaluate_with_info(self,d,b,h,r,previous=None,compact=False):
        p=self.partial(d,b,h,r,previous,compact=compact)
        vals,g,extra,anchor=combine_parts(p,self.config)
        mu,sigma,half=self.measure(d,vals,g,extra,anchor,np.maximum(p['sim0'],p['sim1']),p['margin'])
        return dict(values=vals,gate=g,source_margin=p['margin'],old=p['old'],extended=extra,anchor=anchor,
                    similarity=np.maximum(p['sim0'],p['sim1']),mu=mu,sigma=sigma,half=half)
    def evaluate(self,d,b,h,r):
        return self.evaluate_with_info(d,b,h,r)['values']
