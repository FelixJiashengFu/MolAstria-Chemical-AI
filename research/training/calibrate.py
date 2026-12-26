"""Apply the selected point model. Calibrate intervals using reserved measurements only."""
from .base import *
from .panels import CAL,get_set,truth
from enhanced.engine import combine_parts,weighted_scale,quantile_for,State,compact_meta
from molsol.stack import predict_stack
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
import datetime as dt

def qpair(z,groups,coverage=.90):
    z=np.asarray(z)
    groups=np.asarray(groups)
    assert np.isfinite(z).all() and len(z)>20
    _,ix,count=np.unique(groups,return_inverse=True,return_counts=True)
    order=np.argsort(z)
    slot=np.searchsorted(np.cumsum(1./count[ix][order]),coverage*(len(count)+1),side='left')
    if slot>=len(order):raise ValueError('Insufficient calibration scaffolds')
    mol=float(np.sort(z)[math.ceil((len(z)+1)*coverage)-1])
    group=float(z[order[slot]])
    return dict(n=len(z),scaffolds=len(count),molecular=mol,scaffold=group,selected=max(mol,group))

def run():
    gate_lock('decision.lock')
    split=gate_lock('split.lock')
    assert not (RESULTS/'model.lock.json').is_file()
    c=load(RESULTS/'selection.json')
    s=CatBoostRegressor().load_model(str(ART/'scale_precision.cbm'))
    meta=load(ART/'model.json')['models']['precision']
    scores_raw=[];scores_compact=[];structures=[];margins=[];sources=[]
    for k in CAL:
        p=dict(np.load(CACHE/f'parts_{k}.npz'))
        df,x=get_set(k)
        y=truth(k)
        vals,g,extra,a=combine_parts(p,c['config'])
        mu,sd=predict_stack(x[0],np.maximum(p['sim0'],p['sim1']),vals,meta,s)
        sd=weighted_scale(sd,vals,a,extra,g)
        mu3,sd3=predict_stack(x[0],np.maximum(p['sim0'],p['sim1']),vals[:,:3],compact_meta(meta),s)
        sd3=weighted_scale(sd3,vals[:,:3],a[:,:3],extra[:,:3],g)
        scores_compact.extend(abs(y-mu3)/sd3)
        scores_raw.extend(abs(y-mu)/sd)
        margins.extend(p['margin'])
        sources.extend([k]*len(y))
        structures.extend(df.scaffold)
    scores_raw=np.array(scores_raw)
    structure=np.array(structures)
    source=np.asarray(sources)
    groups=np.asarray(margins)>=0
    quantiles={};compact_q={}
    pool=any(int(mask.sum())<40 or len(np.unique(structure[mask]))<20 for mask in (~groups,groups))
    for name,mask in [('legacy',~groups),('transfer',groups)]:
        if pool:mask=np.ones(len(groups),dtype=bool)
        q=qpair(scores_raw[mask],structure[mask])
        q['source_counts']={k:int((mask&(source==k)).sum()) for k in CAL}
        quantiles[name]=q
        compact_q[name]=qpair(np.asarray(scores_compact)[mask],structure[mask])
    print('Calibration',quantiles,flush=True)
    # The inference manifest contains the runtime state, not the calibration labels.
    files={p.relative_to(OUT).as_posix():sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p!=OUT/'model.json'}
    dump(OUT/'model.json',dict(version='1.2',target='log10(mol/L)',parent=sha256(TUNED/'delta.json'),
           config=c['config'],weights=ENSEMBLE,risk_cut=c['risk_cut'],quantiles=quantiles,sha256=files,
           compact_quantiles=compact_q,compact_risk_cut=c['compact_risk_cut'],
           n_train=split['total_training'],old_count=6096,calibration_count=int(len(source))))
    dump(RESULTS/'calibration.json',dict(coverage_target=.9,partition='pooled' if pool else 'source classifier raw margin >= 0',
              statistic='larger of finite-sample molecular and scaffold-balanced weighted 90th percentiles',
              quantiles=quantiles,compact_quantiles=compact_q))
    files=[RESULTS/'decision.lock.json',RESULTS/'calibration.json',OUT/'model.json',RESULTS/'split.lock.json',
           ROOT/'PROTOCOL.md',ROOT/'INTERVALS.md',*[CACHE/f'parts_{k}.npz' for k in CAL]]
    for folder in ['molsol','second','enhanced','training']:
        files.extend(sorted((ROOT/folder).glob('*.py')))
    freeze('model.lock',files,utc=dt.datetime.now(dt.timezone.utc).isoformat(),ready_for_paired_evaluation=True)
    print('Frozen model:',sha256(RESULTS/'model.lock.json'))
if __name__=='__main__':
    with threadpool_limits(5):run()
