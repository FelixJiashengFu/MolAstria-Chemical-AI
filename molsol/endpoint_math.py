"""Shared scoring math for the scientific audit and the offline application."""
import numpy as np
from .endpoint_nets import TASKS
from .endpoint_catalog import ENDPOINTS,LABELS
LINK={'water':(0,), 'buffer':(2,), 'intrinsic':(3,), 'kinetic':(4,), 'auto':(0,1,2)}
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30.,30.)))

def component_predictions(mu,weights):
    # [query, member, task]. Member order is part of the model.
    w=np.asarray(weights,dtype='d')
    if w.shape!=mu.shape[1:] or not np.all(w>=0) or not np.allclose(w.sum(0),1.,atol=2e-6):
        raise ValueError('Invalid component weights')
    return (mu*w[None,:,:]).sum(1)
def mixing(endpoint,domain,route):
    p=np.zeros((len(domain),len(TASKS)))
    if endpoint=='auto':
        g=sigmoid(domain*route['slope']+route['offset'])
        p[:,0]=1-g
        p[:,1]=g*(1-route['buffer'])
        p[:,2]=g*route['buffer']
    else:
        p[:,TASKS.index(endpoint)]=1.
    return p

def signals(mu,sig,domain,nearest,unseen,meta,endpoint):
    """Estimate error scale using only quantities observable at inference."""
    mix=mixing(endpoint,domain,meta['route'])
    combined=component_predictions(mu,meta['weights'])+np.array(meta['bias'])
    point=(combined*mix).sum(1)
    parts=(mu*mix[:,None,:]).sum(2)
    uncertainty=parts.std(1)
    spread=(sig*mix).sum(1)
    support=(1-nearest)
    a=np.column_stack([np.ones(len(point)),spread.clip(.05,2.5),uncertainty.clip(0,2.5),
                       support,unseen.astype(float),np.maximum(-point-5.,0).clip(0,4)])
    return point,a,parts,mix

def interval_scale(features,coef):
    return (features@np.asarray(coef)).clip(.18,2.8)

def strata(features,endpoint,mix):
    if endpoint=='auto':
        return np.where(mix[:,0]>=.5,'legacy','medicinal')
    return np.where((features[:,4]>.5)|(features[:,3]>.65),'sparse','supported')

def compute(feat,endpoint,mix,meta):
    scale=interval_scale(feat,meta['scales'][endpoint])
    table=meta['quantiles'][endpoint]
    labels=strata(feat,endpoint,mix)
    groups=np.array([lab if lab in table['groups'] else 'pooled' for lab in labels])
    q=np.array([table['groups'][lab]['selected'] for lab in groups])
    n=np.array([table['groups'][lab]['n'] for lab in groups])
    return scale,q*scale,groups,n

def top_references(sim,allowed,k=3):
    # Choose the same source order for identical similarities on each device.
    eligible=np.flatnonzero(allowed)
    if len(eligible)<k:raise ValueError('Insufficient same-endpoint references')
    work=sim[:,eligible].copy()
    rows=np.arange(len(work))
    out=[]
    for _ in range(k):
        j=work.argmax(1)
        out.append(eligible[j])
        work[rows,j]=-1.
    return np.column_stack(out)
