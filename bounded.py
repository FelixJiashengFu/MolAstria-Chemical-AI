"""Exact CPU execution for MolAstria 1.2. Splits independent axes, never context membership.

The model used for frozen GPU scoring lives in molsol.predict. This adapter is local
to the instantiated predictor. It does not edit the installed TabICL package.
"""
import os,time
from molsol.predict import Predictor as SnapshotPredictor

class _Groups:
    """Keep all context rows in a column and all columns within a row."""
    def __init__(self,manager,key,chunk):
        self.manager=manager
        self.key=key
        self.chunk=chunk
        self.calls=0
    def configure(self,**params):
        self.manager.configure(**params)
    def __call__(self,forward_fn,inputs,auto_batch=True,output_repeat=1):
        import torch
        big=inputs[self.key]
        if big.device.type!='cpu' or big.ndim!=4 or not auto_batch:
            return self.manager(forward_fn,inputs,auto_batch,output_repeat)
        if big.size(0)!=1:raise RuntimeError('The bounded CPU profile requires one TabICL view per batch.')
        total=big.size(1)
        self.calls+=1
        start=time.perf_counter()
        if self.key=='features' and os.environ.get('MOLASTRIA_TRACE_CPU'):
            print('CPU view',self.calls,'context+query rows',big.size(2),'groups',total,flush=True)
        result=None
        for begin in range(0,total,self.chunk):
            positions=slice(begin,begin+self.chunk)
            args=inputs.copy()
            for key in [self.key,'y_train']:
                if key in inputs and inputs[key] is not None:
                    assert inputs[key].shape[:2]==big.shape[:2]
                    args[key]=inputs[key][:,positions].contiguous()
            out=self.manager(forward_fn,args,False,output_repeat)
            if result is None:result=out.new_empty((1,total,*out.shape[2:]))
            result[:,positions].copy_(out)
            del out
        if os.environ.get('MOLASTRIA_TRACE_CPU'):
            print('CPU',self.key,self.calls,round(time.perf_counter()-start,3),'s',flush=True)
        return result
class _QueryBlocks:
    """All Q chunks attend to the same projected training K and V at each layer."""
    def __init__(self,forward,chunk=192):
        self.forward=forward
        self.chunk=chunk
    def __call__(self,query,key=None,value=None,cached_kv=None,key_padding_mask=None,attn_mask=None,rope=None,need_kv=False):
        if (query.device.type!='cpu' or query.size(-2)<=self.chunk or key_padding_mask is not None or
            attn_mask is not None or cached_kv is not None or rope is not None):
            return self.forward(query,key,value,cached_kv=cached_kv,key_padding_mask=key_padding_mask,
                                attn_mask=attn_mask,rope=rope,need_kv=need_kv)
        import torch
        from tabicl._model.kv_cache import KVCacheEntry
        first,K,V=self.forward(query[...,:self.chunk,:],key,value,need_kv=True)
        cache=KVCacheEntry(key=K,value=V)
        out=torch.empty_like(query)
        out[...,:self.chunk,:]=first
        for start in range(self.chunk,query.size(-2),self.chunk):
            sl=slice(start,start+self.chunk)
            out[...,sl,:]=self.forward(query[...,sl,:],cached_kv=cache)
        return (out,K,V) if need_kv else out

def bound_cpu(reg):
    if getattr(reg,'_molastria_bounded',False):return reg
    from importlib.metadata import version
    if version('tabicl')!='2.2.1':raise RuntimeError('CPU precision requires the pinned tabicl==2.2.1.')
    m=reg.model_
    if m.training or reg.batch_size!=1:raise RuntimeError('Expected the frozen, single-view regressor')
    col,row=m.col_embedder,m.row_interactor
    assert col.feature_group and m.icl_predictor.tf_icl.rope is None
    col.inference_mgr=_Groups(col.inference_mgr,'features',3)
    row.inference_mgr=_Groups(row.inference_mgr,'embeddings',96)
    for block in m.icl_predictor.tf_icl.blocks:
        block.attn.forward=_QueryBlocks(block.attn.forward)
    reg._molastria_bounded=True
    return reg

class Predictor(SnapshotPredictor):
    def cached(self,name,fn):
        entry=super().cached(name,fn)
        if self.device=='cpu' and name in ('context','enhanced_tabicl','v12_tabicl'):
            bound_cpu(entry[0])
        return entry
