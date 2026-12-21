import sys, math
from .common import *
import torch
from torch import nn
from torch.nn import functional as F
from .graphs import DMPNN
from .chemistry import NAMES
def setup():
    from .platform_utils import recommended_cpu_threads, mps_available, mps_possibly_faulty
    torch.set_num_threads(recommended_cpu_threads() if sys.platform=='darwin' else 3)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.53)
        print(torch.cuda.get_device_name(),torch.__version__,flush=True)
        return 'cuda'
    if mps_available() and not mps_possibly_faulty():
        print('Apple Silicon MPS available (defaulting to CPU for parity/latency)',torch.__version__,flush=True)
    return 'cpu'
def scale(x):
    x=np.asarray(x,dtype=np.float64)
    lo,hi=np.quantile(x,[.002,.998],axis=0)
    c=x.clip(lo,hi)
    return c.mean(0).astype('f'),np.maximum(c.std(0),.02).astype('f')
def column_transform(a,mu,s):
    return ((a-mu)/s).clamp(-5,5)
def init_fixed(obj,x,h,y):
    for name,v in zip(('d_mean','d_std','h_mean','h_std','y_mean','y_std'),
                       (*scale(x),*scale(h),float(np.mean(y)),float(np.std(y)))):
        obj.register_buffer(name,torch.as_tensor(v,dtype=torch.float32))
class FrozenReadout(nn.Module):
    def __init__(self,x,h,y):
        super().__init__()
        init_fixed(self,x,h,y)
        self.graph=nn.Sequential(nn.Dropout(.12),nn.Linear(2048,192),nn.BatchNorm1d(192),nn.SiLU())
        self.chem=nn.Sequential(nn.Linear(len(NAMES),96),nn.BatchNorm1d(96),nn.SiLU())
        self.head=nn.Sequential(nn.Dropout(.20),nn.Linear(288,128),nn.BatchNorm1d(128),
                        nn.SiLU(),nn.Dropout(.1),nn.Linear(128,1))
        self.skip=nn.Linear(len(NAMES),1)
    def forward(self,d,h):
        d=column_transform(d,self.d_mean,self.d_std)
        h=column_transform(h,self.h_mean,self.h_std)
        z=torch.cat((self.graph(h),self.chem(d)),1)
        return ((self.head(z)+self.skip(d)).ravel()*self.y_std)+self.y_mean
def dummy():
    return np.zeros((2,len(NAMES)),'f'),np.zeros((2,2048),'f'),np.array([0,1.])
def lr_factor(i,n):
    f=i/max(n-1,1)
    if f<.08:return .12+.88*f/.08
    return .04+.96*(1+math.cos(math.pi*(f-.08)/.92))/2
