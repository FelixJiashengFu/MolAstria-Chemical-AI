"""Build the decision lock, verify deployment parity, and calibrate on separate lanes."""
from blend import *
from molsol.endpoint_math import strata
from molsol.endpoints import Ensemble
from molsol.platform_utils import resolve_device
import torch
from pathlib import Path
def raw_results(df,model,ends=ENDPOINTS,calibrated=False):
    # Batched reads avoid a large all-pairs similarity matrix.
    tmp={end:[] for end in ends}
    for i in range(0,len(df),128):
        q=df.iloc[i:i+128]
        parts=model.components(*arrays(q))
        for end in ends:
            tmp[end].append(model.readout(parts,q.scaffold,end,calibrated=calibrated))
    return {e:{k:np.concatenate([r[k] for r in v]) for k in v[0]} for e,v in tmp.items()}
def finite_quantile(v,q=.90):
    k=int(np.ceil((len(v)+1)*q))
    if k>len(v) or not np.isfinite(v).all():raise ValueError('Insufficient or non-finite calibration')
    return np.partition(v,k-1)[k-1]
def grouped_quantile(score,sc):
    keys,sid,n=np.unique(np.asarray(sc,dtype=str),return_inverse=True,return_counts=True)
    w=1./n[sid]
    order=np.argsort(score)
    wc=np.cumsum(w[order])
    p=float(score[order[np.searchsorted(wc,.9*wc[-1])]])
    q=float(finite_quantile(score))
    # Keep the molecular quantile if scaffold weighting rests on very few groups.
    return dict(n=len(sc),scaffolds=len(keys),molecular=q,balanced=p,selected=max(q,p) if len(keys)>=30 else q)
def calibrate_table(y,mu,scale,sc,groups):
    score=abs(y-mu)/scale
    pooled=grouped_quantile(score,sc)
    rec={'pooled':pooled}
    # A separate stratum needs enough molecules for a meaningful tail estimate.
    for label in sorted(set(groups)):
        keep=groups==label
        if keep.sum()>=60:
            item=grouped_quantile(score[keep],sc[keep])
            if label=='sparse':item['selected']=max(item['selected'],pooled['selected'])
            rec[str(label)]=item
    return dict(n=len(y),groups=rec)
def verify():
    guard_fit()
    config=load(OUT/'choices.json')
    dev=lane('dev')
    model=Ensemble(DEST,config,resolve_device('auto')[0])
    q=raw_results(dev,model)
    pred=dict(np.load(C/'dev_ensemble.npz'))
    diff={}
    for ep,out in q.items():
        mask=domain_masks(dev)[ep]
        base=(pred['point']*mixing(ep,pred['domain'],config['route'])).sum(1)
        delta=abs(base-out['pred'])
        diff[ep]=dict(max=delta.max(),mean=delta.mean(),p99=np.quantile(delta,.99))
        print(ep,diff[ep])
        if delta.max()>.006 or delta.mean()>.00015:
            raise ValueError('Round-trip mismatch in '+ep)
    dump(OUT/'deployment-dev.json',diff)
    appfiles=[*sorted((APP/'molsol').glob('endpoint*.py')),APP/'molsol/chemistry.py',APP/'molsol/graphs.py',APP/'.models/pretrained/chemeleon_mp.pt']
    paths=[OUT/'split.lock.json',OUT/'development.json',OUT/'choices.json',OUT/'deployment-dev.json',*appfiles,*sorted(DEST.iterdir())]
    paths.extend([BASE/f for f in ('train.py','kernels.py','extend_trees.py','data.py','blend.py','calibrate.py')])
    seal('decisions',paths)
def calibrate():
    if (OUT/'model.lock.json').exists():raise FileExistsError('Frozen model')
    check()
    config=load(OUT/'choices.json')
    df=lane('cal')
    model=Ensemble(DEST,config,resolve_device('auto')[0])
    out=raw_results(df,model)
    qtabs={}
    for ep,mask in domain_masks(df).items():
        z=out[ep]
        mu=z['pred'][mask]
        feat=z['features'][mask]
        scale=interval_scale(feat,config['scales'][ep])
        label=strata(feat,ep,z['mix'][mask])
        qtabs[ep]=calibrate_table(df.y.to_numpy()[mask],mu,scale,df.scaffold.to_numpy()[mask],label)
        print(ep,qtabs[ep])
    config['target_coverage']=.90
    config['quantiles']=qtabs
    config['sha256']={p.name:sha256(p) for p in sorted(DEST.iterdir()) if p.name!='model.json'}
    dump(OUT/'calibration.json',qtabs)
    dump(DEST/'model.json',config)
    seal('model',[OUT/'calibration.json',OUT/'decisions.lock.json',DEST/'model.json',BASE/'evaluate.py'])
    print('Model frozen',sha256(OUT/'model.lock.json'))
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):
        {'verify':verify,'calibrate':calibrate}[sys.argv[1]]()
