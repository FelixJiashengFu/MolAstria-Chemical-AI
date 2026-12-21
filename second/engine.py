"""Continued state for the original precision mode. Original scoring remains selectable."""
from .shared import *
from .continue_train import load_continued
from molsol.platform_utils import is_apple_silicon
from molsol.stack import scale_input,scale_value
from molsol.kernel import predict_krr
from molsol.modern import ICL,ICLHASH
def augment(prec):
    delta=load(TUNED/'delta.json')
    assert delta['parent']==sha256(ART/'model.json') and delta['weights']==W
    prec['scale_quantile']=delta['quantile']
    return delta

class State:
    def __init__(self,host):
        self.host=host
        self.device=host.device
        self.meta=augment(host.meta['models']['precision'])
        self.state=dict(np.load(TUNED/'spatial_append.npz'))
        self.all_bits=np.vstack([host.ref[1],np.unpackbits(self.state['extra_b'],axis=1)])
        with (TUNED/'additions.csv').open(encoding='utf-8') as f:self.index=host.index+list(csv.DictReader(f))
        self.keys={r['key'] for r in self.index}
        self.scaffolds={r['scaffold'] for r in self.index}
        assert len(self.index)==len(self.all_bits)==len(self.state['alpha'])
    def blocks(self,x,b,h,r):
        from catboost import CatBoostRegressor
        cache=self.host.cached
        def trees():
            return [CatBoostRegressor().load_model(str(TUNED/f'hybrid_{s}.cbm')) for s in [7,71]]
        inp=np.column_stack((x,b[:,load(ART/'hybrid_bits.json')]))
        a=np.mean([m.predict(inp,thread_count=self.host.threads) for m in cache('additional_trees',trees)],axis=0)
        def reference():
            v=self.state
            return (np.vstack([self.host.ref[0],v['extra_x']]),self.all_bits,
                    np.vstack([archive('spatial')['h3'],v['extra_h']]))
        k=predict_krr(self.state,cache('augmented_ref',reference),x,b,r)
        m=cache('trained_fusion',lambda:[load_continued(s,self.meta['method'],self.device) for s in (97,347)])
        f=branch_predict(m,np.column_stack([x,h,r]),self.device)
        return a,k,f
    def context(self):
        from tabicl import TabICLRegressor
        if sha256(ICL)!=ICLHASH:raise ValueError('Invalid TabICL checkpoint')
        state=archive('tab3d')
        v=np.load(TUNED/'context_extension.npz')
        model=TabICLRegressor(n_estimators=self.meta['estimators'],batch_size=1,device=self.host.tabicl_device,
                     allow_auto_download=False,model_path=str(ICL),use_amp=False,use_fa3=False,
                     n_jobs=self.host.threads if is_apple_silicon() else 4,
                     random_state=SEED,offload_mode='auto')
        model.fit(np.vstack([state['tx'],v['x']]),np.concatenate([state['ty'],v['y']]))
        return model,state
    def evaluate(self,x,b,h,r):
        a,k,f=self.blocks(x,b,h,r)
        model,state=self.host.cached('enhanced_tabicl',self.context)
        tab=model.predict(context_features(x,h,r,state))
        return np.column_stack([a,k,f,tab])
