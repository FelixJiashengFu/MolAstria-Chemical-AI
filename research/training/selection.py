"""Fit only on training data, rank candidates using two development panels, then freeze."""
from .develop import OLD,EXT,HEADS,EST
from .base import *
from .panels import DEV,truth,get_set
from enhanced.engine import combine_parts
from molsol.stack import predict_stack
from catboost import CatBoostRegressor
import itertools
from threadpoolctl import threadpool_limits

def obj(m):
    return m['mae']+.20*m['rmse']
def run():
    gate_lock('split.lock')
    assert not (RESULTS/'decision.lock.json').exists()
    p={k:dict(np.load(CACHE/f'parts_{k}.npz')) for k in DEV}
    y={k:truth(k) for k in DEV}
    dev={k:get_set(k)[1][0] for k in DEV}
    base={k:scores(y[k],p[k]['old']@W) for k in DEV}
    print('Original',base,flush=True)
    heads=[[h] for h in HEADS]+[list(HEADS),list(HEADS[:2]),['relative','long'],['transfer','relative','long']]
    gates=[
        dict(slope=.85,analog=4.,offset=-1.2,floor=0.),
        dict(slope=.65,analog=5.,offset=0.,floor=0.),
        dict(slope=1.15,analog=5.,offset=.3,floor=.02),
        dict(slope=.45,analog=4.,offset=.35,floor=.08),
        dict(slope=.18,analog=2.,offset=.9,floor=.1),
        dict(slope=.0,analog=0.,offset=0.,floor=1.)]
    cases=[]
    for orig,enhanced,tags,gate in itertools.product(['original',*OLD],EXT,heads,gates):
        config=dict(original_kernel=orig,extended_kernel=enhanced,networks=tags,gate=gate,estimators=EST)
        stats={};means={}
        for k in DEV:
            values,g,_,_=combine_parts(p[k],config)
            stats[k]=scores(y[k],values@W)
            means[k]=g.mean()
        w0,w1=[obj(stats[k]) for k in DEV]
        base0=obj(base[DEV[0]])
        # Explicit retention penalty. Prefer avoiding an increase over 0.002 on the historical development set.
        penalty=2.0*max(w0-base0-.002,0.)+max(stats[DEV[0]]['mae']-base[DEV[0]]['mae']-.002,0.)
        key=.52*w0+.48*w1+penalty
        cases.append(dict(config=config,eval=stats,mean_gate=means,objective=key,retention_penalty=penalty))
    cases.sort(key=lambda q:q['objective'])
    # Within a narrow tolerance, prefer an average of independent optimization paths.
    good=[r for r in cases if r['objective']<=cases[0]['objective']+.001]
    best=min(good,key=lambda r:(-len(r['config']['networks']),r['objective']))
    c=best['config']
    print('Selected',best,flush=True)
    assert best['objective']<.52*obj(base['epa_dev'])+.48*obj(base['dev'])
    by_source={}
    for k in DEV:
        indiv={k1:scores(y[k],a) for k1,a in p[k].items() if k1.startswith(('trees','kernel_','nn_','context'))}
        indiv.update({'old_'+n:scores(y[k],p[k]['old'][:,i]) for i,n in enumerate(ENSEMBLE)})
        by_source[k]=indiv
    details=[]
    for i,rec in enumerate(cases):
        cf=rec['config']
        details.append(dict(rank=i+1,objective=rec['objective'],old_kernel=cf['original_kernel'],new_kernel=cf['extended_kernel'],
            heads='+'.join(cf['networks']),gate=gates.index(cf['gate']),selected=(cf==c),
            **{k+'_'+m:rec['eval'][k][m] for k in DEV for m in ('mae','rmse','over2')}))
    pd.DataFrame(details).to_csv(RESULTS/'development.csv',index=False)
    # Materialize exactly those weights needed for deployment.
    for tag in c['networks']:
        (OUT/tag).mkdir(exist_ok=True)
        for f in (CACHE/'neural'/tag).glob('*.pt'):shutil.copyfile(f,OUT/tag/f.name)
    for name in [c['original_kernel'],c['extended_kernel']]:
        if name!='original':shutil.copyfile(CACHE/f'kernel_{name}.npz',OUT/f'kernel_{name}.npz')
    scale_model=CatBoostRegressor().load_model(str(ART/'scale_precision.cbm'))
    meta=load(ART/'model.json')['models']['precision']
    from enhanced.engine import weighted_scale,compact_meta
    cut=[];ccut=[]
    for k in DEV:
        v,g,ext,a=combine_parts(p[k],c)
        sim=np.maximum(p[k]['sim0'],p[k]['sim1'])
        _,s=predict_stack(dev[k],sim,v,meta,scale_model)
        cut.append(weighted_scale(s,v,a,ext,g))
        _,sc=predict_stack(dev[k],sim,v[:,:3],compact_meta(meta),scale_model)
        ccut.append(weighted_scale(sc,v[:,:3],a[:,:3],ext[:,:3],g))
    risk_cut=float(np.quantile(np.concatenate(cut),.75))
    conf=dict(rules='0.52 EPA + 0.48 ChEMBL objective plus retention penalty. Prefer more heads within 0.001 of optimum.',
            candidates=len(cases),config=c,weights=ENSEMBLE,initial=base,selected=best,strict_best=cases[0],
            components=by_source,gate_options=gates,risk_cut=risk_cut,
            compact_risk_cut=float(np.quantile(np.concatenate(ccut),.75)))
    dump(RESULTS/'selection.json',conf)
    files=[RESULTS/'selection.json',RESULTS/'development.csv',RESULTS/'split.lock.json',ROOT/'COMPACT.md',
           RESULTS/'trees.json',RESULTS/'kernel.json',RESULTS/'context_dev.json',
           *sorted(RESULTS.glob('nn_*.json')),*sorted(t for t in OUT.rglob('*') if t.is_file()),
           *[CACHE/f'parts_{k}.npz' for k in DEV]]
    freeze('decision.lock',files,selection=c)
if __name__=='__main__':
    with threadpool_limits(5):run()
