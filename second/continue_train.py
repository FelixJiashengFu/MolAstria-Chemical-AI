from .shared import *
import torch.nn.functional as F
from torch import nn
from molsol.neural import lr_factor
from molsol.chemistry import NAMES
from molsol.kernel import scale
SEEDS=[97,347]
EPOCHS=36
class Continued(nn.Module):
    def __init__(self,parent,adapter):
        super().__init__()
        self.parent=parent
        self.adapter=adapter
        if adapter:
            # A shared correction with two interacting views. The last layer starts
            # exactly at zero, so the original eight outputs are preserved.
            self.phys=nn.Linear(len(NAMES),80)
            self.geo=nn.Linear(720,80)
            self.ctrl=nn.Linear(160,80)
            self.res=nn.Sequential(nn.SiLU(),nn.Dropout(.15),nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.res[-1].weight)
            nn.init.zeros_(self.res[-1].bias)
    def forward(self,x):
        z=self.parent(x)
        if not self.adapter:return z
        v=((x-self.parent.mean)/self.parent.scale).clamp(-4,4)
        a,b=self.phys(v[:,:len(NAMES)]),self.geo(v[:,-720:])
        g=self.ctrl(torch.cat([a,b],1)).sigmoid()
        return z+3*torch.tanh(self.res(a*g+b*(1-g))/3)
def load_continued(seed,method,device,path=TUNED):
    m=Continued(load_branch(seed),method=='gated')
    m.load_state_dict(torch.load(path/f'{method}_{seed}.pt',map_location='cpu',weights_only=True),strict=True)
    return m.to(device).eval()
