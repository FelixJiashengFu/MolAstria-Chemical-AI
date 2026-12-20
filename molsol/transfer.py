import argparse, time, math
from .chemistry import NAMES
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem
from .graphs import DMPNN,collate,graph
from .neural import FrozenReadout,setup,lr_factor,dummy
from .kernel import prior
from .common import *
class Transfer(nn.Module):
    def __init__(self,encoder,head,beta):
        super().__init__()
        self.encoder=encoder
        self.head=head
        self.register_buffer('beta',torch.as_tensor(beta,dtype=torch.float32))
        self.cols=[NAMES.index(n)
                   for n in ['MolLogP','MolWt','NumRotatableBonds','aromatic_fraction']]
    def forward(self,g,d):
        h=self.encoder(g)
        return self.head(d,h)+d[:,self.cols]@self.beta[1:]+self.beta[0]
    @classmethod
    def empty(cls):
        return cls(DMPNN(),FrozenReadout(*dummy()),np.zeros(5))
