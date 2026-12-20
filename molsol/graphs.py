from typing import NamedTuple
import csv, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem
from .common import RESULTS,CACHE,PRE,dump,sha256
from .sources import check
HYB=Chem.rdchem.HybridizationType
EDGE_TYPES=(Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC)
ATOMS=(list(range(1,37))+[53], list(range(6)),[-1,-2,1,2,0],list(range(4)),list(range(5)),
       [HYB.S,HYB.SP,HYB.SP2,HYB.SP2D,HYB.SP3,HYB.SP3D,HYB.SP3D2])
OFFSETS=np.cumsum([0]+[len(a)+1 for a in ATOMS])
LOOKUPS=[{num:j+base for j,num in enumerate(a)} for a,base in zip(ATOMS,OFFSETS)]
def graph(m):
    n=m.GetNumAtoms()
    v=np.zeros((n,72),np.float32)
    for i,a in enumerate(m.GetAtoms()):
        vals=(a.GetAtomicNum(),a.GetTotalDegree(),a.GetFormalCharge(),int(a.GetChiralTag()),
              a.GetTotalNumHs(),a.GetHybridization())
        for j,val in enumerate(vals):
            v[i,LOOKUPS[j].get(val,OFFSETS[j+1]-1)]=1
        v[i,-2:]=[a.GetIsAromatic(),a.GetMass()*0.01]
    f=np.zeros((m.GetNumBonds(),14),np.float32)
    src=np.empty((m.GetNumBonds(),2),dtype=np.int64)
    for j,b in enumerate(m.GetBonds()):
        t=b.GetBondType()
        if t not in EDGE_TYPES:raise ValueError('unsupported_bond')
        f[j,1+EDGE_TYPES.index(t)]=1
        f[j,5:7]=[b.GetIsConjugated(),b.IsInRing()]
        f[j,7+min(6,int(b.GetStereo()))]=1
        src[j]=[b.GetBeginAtomIdx(),b.GetEndAtomIdx()]
    return v,f.repeat(2,axis=0),src.reshape(-1)
class Batch(NamedTuple):
    v:torch.Tensor
    e:torch.Tensor
    src:torch.Tensor
    dst:torch.Tensor
    rev:torch.Tensor
    batch:torch.Tensor
    counts:torch.Tensor
def collate(graphs,device):
    v,e,edge=zip(*graphs)
    counts=np.array(list(map(len,v)),dtype=np.int64)
    prefix=np.cumsum(counts)-counts
    src=np.concatenate([s+i for s,i in zip(edge,prefix)])
    rev=np.arange(len(src),dtype=np.int64)^1
    index=np.repeat(np.arange(len(v),dtype=np.int64),counts)
    return Batch(*(torch.as_tensor(a,device=device) for a in
          (np.vstack(v),np.vstack(e),src,src[rev],rev,index,counts)))
class DMPNN(nn.Module):
    def __init__(self,hidden=2048,depth=6):
        super().__init__()
        self.depth=depth
        self.W_i=nn.Linear(86,hidden,bias=False)
        self.W_h=nn.Linear(hidden,hidden,bias=False)
        self.W_o=nn.Linear(72+hidden,hidden,bias=True)
    def forward(self,g):
        v,e,src,dst,rev,batch,counts=g
        h0=self.W_i(torch.cat([v.index_select(0,src),e],1))
        h=F.relu(h0)
        def incoming(x):
            return x.new_zeros(len(v),x.size(1)).index_add_(0,dst,x)
        for _ in range(self.depth-1):
            msg=incoming(h).index_select(0,src)-h.index_select(0,rev)
            h=F.relu(self.W_h(msg)+h0)
        r=F.relu(self.W_o(torch.cat([v,incoming(h)],1))).float()
        return r.new_zeros(len(counts),r.size(1)).index_add_(0,batch,r)/counts[:,None]
    @classmethod
    def foundation(cls):
        path=PRE/'chemeleon_mp.pt'
        check(path)
        w=torch.load(path,weights_only=True,map_location='cpu')
        hp=w['hyper_parameters']
        assert (hp['depth'],hp['d_h'],hp['activation'],hp['undirected'])==(6,2048,'relu',False)
        model=cls()
        model.load_state_dict(w['state_dict'],strict=True)
        return model
@torch.inference_mode()
def encode(model,graphs,device,batch_size=64):
    model.to(device).eval()
    return np.concatenate([model(collate(graphs[k:k+batch_size],device)).cpu().numpy()
                            for k in range(0,len(graphs),batch_size)])
