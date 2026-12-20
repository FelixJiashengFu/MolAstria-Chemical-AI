import time, os
from .common import *
from .chemistry import NAMES
def scale(a):
    x=np.asarray(a,dtype=np.float64)
    # Bound extreme descriptors using statistics from the training fold only.
    lo,hi=np.quantile(x,[.003,.997],axis=0)
    x=x.clip(lo,hi)
    return x.mean(0).astype('f'),np.maximum(x.std(0),.01).astype('f')
def represent(x,b,h,stats):
    D=np.clip((x-stats['mu'])/stats['sd'],-4,4).astype('f')
    H=np.clip((h-stats['hm'])/stats['hs'],-5,5).astype('f')
    B=b.astype('f')
    P=D[:,[NAMES.index(j) for j in ['MolLogP','MolWt','TPSA','aromatic_fraction','NumRotatableBonds',
         'NumHDonors','NumHAcceptors','FractionCSP3','RingCount','NumHeteroatoms']]]
    return (D,H,B,P)
def dist(x,y):
    r=x@y.T
    r *= -2
    r += (x*x).sum(1)[:,None]
    r += (y*y).sum(1)[None,:]
    return np.maximum(r,0,out=r)
def tanimoto(b,c):
    u=b@c.T
    return u/np.maximum(b.sum(1)[:,None]+c.sum(1)[None,:]-u,1)
def mixed(a,q):
    # Positive semidefinite scale mixture. Same kernel during training and deployment.
    d,h,b,p=a
    dt,ht,bt,pt=q
    k=0.40*tanimoto(b,bt)
    k += .12*(d@dt.T)/d.shape[1]
    k += .15*(h@ht.T)/h.shape[1]
    k += .23*(p@pt.T)/p.shape[1]
    k += 1.0
    for z,t,w in [(d,dt,.48),(h,ht,.65),(p,pt,.45)]:
        r=dist(z,t)/z.shape[1]
        # Rational quadratic kernel with a range of length scales.
        k += w/(1+.7*r)
    return k
def prior(d):
    j=[NAMES.index(k) for k in ['MolLogP','MolWt','NumRotatableBonds','aromatic_fraction']]
    return np.column_stack((np.ones(len(d)),d[:,j]))
def predict_krr(state,ref,x,b,h):
    a=represent(*ref,state)
    out=[]
    for i in range(0,len(x),256):
        block=slice(i,i+256)
        q=represent(x[block],b[block],h[block],state)
        out.append(mixed(q,a)@state['alpha']+prior(x[block])@state['beta'])
    return np.concatenate(out)
