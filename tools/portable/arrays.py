"""NumPy-only inference for exactly the graph, head and symmetric tree layouts in 1.3."""
from pathlib import Path
import numpy as np
from .common import PRE,sha256

def read_state(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def collate(graphs,device='cpu'):
    if device!='cpu':raise ValueError('Only CPU is available in the portable build')
    v,e,edge=zip(*graphs)
    counts=np.array([len(r) for r in v],dtype=np.int64)
    prefix=np.cumsum(counts)-counts
    src=np.concatenate([s+i for s,i in zip(edge,prefix)])
    rev=np.arange(len(src),dtype=np.int64)^1
    return np.vstack(v),np.vstack(e),src,src[rev],rev,prefix,counts

class Encoder:
    def __init__(self,meta):
        f=PRE/'chemeleon_mp.npz'
        if sha256(f)!=meta['encoder']:raise ValueError('Graph encoder checksum mismatch')
        self.params=read_state(f)
    def __call__(self,batch):
        v,e,src,dst,rev,prefix,counts=batch
        weights=self.params
        first=np.column_stack([v[src],e])@weights['W_i.weight'].T
        h=np.maximum(first,0)
        def aggregate(a):
            out=np.zeros((len(v),a.shape[1]),dtype=np.float32)
            np.add.at(out,dst,a)
            return out
        for _ in range(5):
            msg=aggregate(h)[src]-h[rev]
            h=msg@weights['W_h.weight'].T
            h+=first
            np.maximum(h,0,out=h)
        atom=np.column_stack([v,aggregate(h)])@weights['W_o.weight'].T
        atom+=weights['W_o.bias']
        np.maximum(atom,0,out=atom)
        return np.add.reduceat(atom,prefix,axis=0)/counts[:,None].astype('f')

def linear(z,state,name):
    mat=z@state[name+'.weight'].T
    bias=state.get(name+'.bias')
    if bias is not None:mat+=bias
    return mat
def block(z,state,layer,norm):
    z=linear(z,state,layer)
    z-=state[norm+'.running_mean']
    z/=np.sqrt(state[norm+'.running_var']+np.float32(1.e-5))
    z*=state[norm+'.weight']
    z+=state[norm+'.bias']
    return z/(1+np.exp(-z.clip(-80.,80.)))
def readout(state,features,device):
    d,h,b,prior=features
    xs=[block(d,state,'desc.0','desc.1'),block(h,state,'graph.1','graph.2')]
    if 'fp.1.weight' in state:xs.append(block(b,state,'fp.1','fp.2'))
    z=block(np.column_stack(xs),state,'trunk.0','trunk.1')
    z=block(z,state,'trunk.4','trunk.5')
    return (linear(z,state,'residual')+prior,.16+np.logaddexp(0,linear(z,state,'scale')),
            linear(z,state,'domain')[:,0],None)
def restore(path,config,device):
    state=read_state(path)
    if bool(config['use_fp'])!=('fp.1.weight' in state):raise ValueError('Invalid head layout')
    return state

class SymmetricTrees:
    """Oblivious tree evaluator. IEEE float32 feature thresholds, float64 leaf sums."""
    def load_model(self,p):
        self.model=read_state(p)
        return self
    def predict(self,x,ntree_end=0,thread_count=None):
        m=self.model
        data=np.asarray(x,dtype='f')
        n=len(m['starts'])
        if ntree_end not in (0,n):raise ValueError('The portable model evaluates the full ensemble')
        pred=np.zeros(len(x),dtype='d')
        for i in range(0,n,1024):
            sl=slice(i,i+1024)
            ix=m['features'][sl]
            border=m['borders'][sl]
            index=np.zeros((len(data),len(ix)),dtype=np.int32)
            for j in range(ix.shape[1]):
                index+=(data[:,ix[:,j]]>border[:,j]).astype(np.int32)<<j
            pred+=m['leaves'][m['starts'][sl]+index].sum(1)
        return pred*float(m['scale'])+float(m['bias'])
