import math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import *
from .chemistry import NAMES
from .kernel import prior,scale
from .neural import setup,lr_factor
class RankLayer(nn.Module):
    def __init__(self,inp,out,k):
        super().__init__()
        self.fc=nn.Linear(inp,out,bias=False)
        self.left=nn.Parameter(torch.empty(k,inp).bernoulli_(.5)*2-1)
        self.right=nn.Parameter(torch.ones(k,out))
        self.bias=nn.Parameter(torch.zeros(k,out))
    def forward(self,x):
        return self.fc(x*self.left)*self.right+self.bias
class Fusion(nn.Module):
    def __init__(self,dim=len(NAMES)+2048+720,k=8):
        super().__init__()
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        self.register_buffer('trend',torch.zeros(5))
        self.cols=[NAMES.index(s) for s in ('MolLogP','MolWt','NumRotatableBonds','aromatic_fraction')]
        self.net=nn.Sequential(RankLayer(dim,256,k),nn.SiLU(),nn.Dropout(.18),
                               RankLayer(256,192,k),nn.SiLU(),nn.Dropout(.15),
                               RankLayer(192,128,k),nn.SiLU(),nn.Dropout(.1))
        self.output=nn.Parameter(torch.randn(k,128)*.07)
        self.shift=nn.Parameter(torch.zeros(k))
    def forward(self,x):
        norm=((x-self.mean)/self.scale).clamp(-4,4)
        # Balance block energies instead of letting the longest fingerprint dominate.
        a,b,c=norm.split([len(NAMES),2048,720],dim=1)
        v=torch.cat((a*2.5,b*.58,c),1)
        z=self.net(v[:,None,:])
        prior=x[:,self.cols]@self.trend[1:]+self.trend[0]
        return (z*self.output).sum(-1)+self.shift+prior[:,None]
