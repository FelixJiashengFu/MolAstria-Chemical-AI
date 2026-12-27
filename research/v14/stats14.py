"""Predeclared metrics with paired scaffold or molecule resampling. No fitting."""
from base14 import *
from devstudy import rank,auc
REPS=2000
def boot_counts(groups,seed=1408,n=REPS):
    rng=np.random.default_rng(seed)
    k=int(np.max(groups)+1)
    for i in range(0,n,24):
        b=min(24,n-i)
        keys=rng.integers(0,k,(b,k))+np.arange(b)[:,None]*k
        yield np.bincount(keys.ravel(),minlength=b*k).reshape(b,k)
def bounds(seq):
    return [float(t) for t in np.nanpercentile(seq,[2.5,97.5])]
def paired_mean(labels,delta):
    _,groups=np.unique(labels,return_inverse=True)
    w=np.bincount(groups);s=np.bincount(groups,weights=delta)
    estimates=np.concatenate([(m@s)/(m@w) for m in boot_counts(groups)])
    return bounds(estimates)
def auc_boot(groups,y,models):
    """Positive versus negative concordance with 1/2 credit for tied scores."""
    _,g=np.unique(groups,return_inverse=True)
    pos=(y==1).astype(float)
    assert np.all(y>=0)
    info={}
    for tag,score in models.items():
        order=np.argsort(score)
        start=np.r_[0,1+np.flatnonzero(np.diff(score[order]))]
        info[tag]=(g[order],pos[order],start)
    samples={k:[] for k in models}
    for counts in boot_counts(g):
        for name,(rows,positive,first) in info.items():
            w=counts[:,rows]
            a=np.add.reduceat(w*positive,first,axis=1)
            b=np.add.reduceat(w*(1.-positive),first,axis=1)
            denom=a.sum(1)*b.sum(1)
            num=(a*(np.cumsum(b,axis=1)-.5*b)).sum(1)
            samples[name].extend(np.divide(num,denom,out=np.full_like(num,np.nan),where=denom>0))
    reps={k:np.array(v) for k,v in samples.items()}
    return {name:dict(auc=auc(y,score),interval=bounds(reps[name]),
                difference=float(auc(y,models['model'])-auc(y,score)),delta_ci=bounds(reps['model']-reps[name]))
            for name,score in models.items()},bounds(reps['continued']-reps['matched'])
def avg_precision(y,s):
    idx=np.argsort(-s)
    stop=np.r_[np.flatnonzero(np.diff(s[idx])),len(s)-1]
    p=np.cumsum(y[idx])[stop]
    return float(np.sum((p/(stop+1))*np.diff(np.r_[0,p]))/p[-1])
def calibration(y,p):
    p=np.clip(p,1e-12,1.-1.e-12)
    g=np.minimum((p*10).astype(int),9)
    bins=[];err=0.
    for j in range(10):
        ix=g==j
        if not ix.any():continue
        observed=y[ix].mean();forecast=p[ix].mean()
        bins.append(dict(bin=j,count=int(ix.sum()),observed=float(observed),forecast=float(forecast)))
        err+=abs(observed-forecast)*ix.mean()
    return dict(brier=float(np.mean((p-y)**2)),nll=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),ece=float(err)),bins
def score_class(y,s,prob=None):
    info=dict(n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),auc=auc(y,s),ap=avg_precision(y,s))
    if prob is None:return info,[]
    report,bins=calibration(y,prob)
    info.update(report)
    return info,bins
def real(y,p,lo=None,hi=None,tail_cut=-5.):
    diff=p-y;tail=y<=tail_cut
    row=dict(n=len(y),mae=float(np.mean(abs(diff))),bias=float(diff.mean()),rmse=float(np.sqrt(np.mean(diff**2))),
             spearman=rank(y,p),tail_n=int(tail.sum()),tail_mae=float(abs(diff[tail]).mean()) if tail.any() else None,
             tail_bias=float(diff[tail].mean()) if tail.any() else None)
    if lo is not None:
        width=hi-lo
        row.update(coverage=float(np.mean((lo<=y+1e-7)&(y<=hi+1e-7))),width=float(np.mean(width)),
                   interval_score=float((width+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)).mean()))
    return row
def paired_regression(y,new,base,lo,hi,oldlo,oldhi,groups):
    now=real(y,new,lo,hi)
    old=real(y,base,oldlo,oldhi)
    delta=abs(new-y)-abs(base-y)
    return dict(n=len(y),scaffolds=len(set(groups)),current=now,parent=old,
                delta_mae=float(delta.mean()),ci=paired_mean(groups,delta))
def wide_record(panel,name,comparison):
    a,b=comparison['current'],comparison['parent']
    row=dict(panel=panel,endpoint=name,n=comparison['n'],scaffolds=comparison['scaffolds'],delta=comparison['delta_mae'],
             ci_low=comparison['ci'][0],ci_high=comparison['ci'][1])
    for tag,z in [('13',b),('14',a)]:row.update({k+tag:v for k,v in z.items() if k!='n'})
    return row
