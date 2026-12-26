"""Endpoint-specific structure-only solubility heads for frozen CheMeleon graphs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .chemistry import NAMES
TASKS=('water','solution','buffer','intrinsic','kinetic')
PHYS=('MolLogP','MolWt','TPSA','aromatic_fraction','NumRotatableBonds',
      'NumHDonors','NumHAcceptors','FractionCSP3','RingCount','COOH','amine',
      'aza','phenol','amide','max_aromatic_system')
P_IDX=[NAMES.index(n) for n in PHYS]

class Head(nn.Module):
    """Shared residual network with an optional folded binary fingerprint input."""
    def __init__(self,width=256,use_fp=False,drop=.19):
        super().__init__()
        self.use_fp=use_fp
        self.desc=nn.Sequential(nn.Linear(len(NAMES),128),nn.BatchNorm1d(128),nn.SiLU(),nn.Dropout(drop/2))
        self.graph=nn.Sequential(nn.Dropout(drop*.65),nn.Linear(2048,width,bias=False),
                                 nn.BatchNorm1d(width),nn.SiLU(),nn.Dropout(drop))
        if use_fp:
            self.fp=nn.Sequential(nn.Dropout(.15),nn.Linear(512,96,bias=False),nn.BatchNorm1d(96),nn.SiLU(),nn.Dropout(.3))
        self.trunk=nn.Sequential(nn.Linear(128+width+96*int(use_fp),width),nn.BatchNorm1d(width),nn.SiLU(),
                                 nn.Dropout(drop),nn.Linear(width,128),nn.BatchNorm1d(128),nn.SiLU(),nn.Dropout(drop/2))
        self.residual=nn.Linear(128,len(TASKS))
        self.scale=nn.Linear(128,len(TASKS))
        self.domain=nn.Linear(128,1)
        self.aux=nn.Linear(128,2)

    def forward(self,d,h,b,p):
        v=[self.desc(d),self.graph(h)]
        if self.use_fp:v.append(self.fp(b))
        z=self.trunk(torch.cat(v,1))
        return p+self.residual(z),.16+F.softplus(self.scale(z)),self.domain(z).squeeze(-1),self.aux(z)

def transform(x,b,h,stats):
    d=np.clip((x-stats['dm'])/stats['ds'],-5.,5.).astype('f')
    g=np.clip((h-stats['hm'])/stats['hs'],-6.,6.).astype('f')
    fp=np.max(b.reshape(len(b),4,512),axis=1).astype('f')
    prior=d[:,P_IDX]@stats['beta'][1:]+stats['beta'][0]
    return d,g,fp,prior.astype('f')

@torch.inference_mode()
def forward(model,features,device,batch=384):
    results=[]
    for i in range(0,len(features[0]),batch):
        args=[torch.as_tensor(a[i:i+batch],device=device) for a in features]
        results.append([t.cpu().numpy() for t in model(*args)])
    return tuple(np.concatenate(v) for v in zip(*results))

def restore(path,config,device):
    net=Head(**config)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return net.to(device).eval()
