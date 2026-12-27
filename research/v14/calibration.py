"""Calibrate only after choices are frozen. The blind panels remain sealed."""
from panels14 import *
from molsol.readouts14 import scale_for,interval_features,calibrated_prob,assay_interval
from molsol.screen_math import TARGETS,LOW,HIGH,logistic
from molsol.temperature import inverse_k,offset,predict_slopes,ROOM
from second_fit import pairs,second_prediction,pair_stat,distances,dataset
from scipy.optimize import minimize
def finite90(a):
    z=np.asarray(a,float)
    k=int(math.ceil(.9*(len(z)+1)))
    if k>len(z) or not np.isfinite(z).all():raise ValueError('Insufficient calibration set')
    return float(np.partition(z,k-1)[k-1])
def balanced(e,sc):
    keys,ids,n=np.unique(sc,return_inverse=True,return_counts=True)
    order=np.argsort(e)
    cw=np.cumsum(1/n[ids[order]])
    q=float(e[order[np.searchsorted(cw,.9*cw[-1])]])
    mol=finite90(e)
    return dict(n=len(e),scaffolds=len(keys),molecular=mol,balanced=q,q=max(mol,q) if len(keys)>=30 else mol)
def quantiles(rows,err,groups):
    scaffold=np.array([r['scaffold'] for r in rows])
    table={'pooled':balanced(err,scaffold)}
    for name in np.unique(groups):
        select=groups==name
        if select.sum()<60:continue
        item=balanced(err[select],scaffold[select])
        if name.endswith('sparse'):item['q']=max(item['q'],table['pooled']['q'])
        table[str(name)]=item
    return table
def onset(x,y):
    # A common temperature and ordered intercepts keep all events nested.
    mask=y>=0
    def bias(w):return np.array([w[1]+w[2],w[1],w[1]-w[3]])
    def objective(w):
        z=x*w[0]+bias(w)
        ll=(np.logaddexp(z,0)-y*z)[mask].sum()
        return ll+.5*((w[0]-1)**2+np.sum(bias(w)**2))
    model=minimize(objective,[1.,0.,.01,.01],method='L-BFGS-B',bounds=[(.08,4.),(-4.,4.),(0.,4.),(0.,4.)],
                   options={'maxiter':500,'ftol':1.e-10})
    if not model.success:raise ValueError(model.message)
    offsets=bias(model.x)
    return dict(n=int(len(y)),slope=float(model.x[0]),offsets=offsets.tolist())
def old_platt(z,y):
    # Each threshold has its own calibration of the same 1.3 kinetic rank score.
    mask=y>=0
    def objective(w):
        raw=w[0]*z[mask]+w[1]
        return np.mean(np.logaddexp(raw,0)-y[mask]*raw)+.00015*(w@w)
    model=minimize(objective,[1.,0.],bounds=[(.01,20.),(-30.,30.)],method='L-BFGS-B')
    if not model.success:raise ValueError(model.message)
    return dict(n=int(mask.sum()),slope=float(model.x[0]),offset=float(model.x[1]),rate=float(y[mask].mean()))
def probability():
    check('inputs');check('choice')
    if (RES/'probability.lock.json').exists():raise FileExistsError('Fitted probability calibration')
    meta=load(RES/'configuration.json')
    engine=Readouts(parent_model(),V14,meta)
    rows=assay_rows('prob')
    z=for_rows(export_panel('assay','prob',engine),rows)
    q,ok,y,mw=assay_labels(rows)
    score=z['old_kinetic']+3.+np.log10(mw.astype(float))
    data=onset(z['logits'],y)
    oldcal=[old_platt(score,t) for t in y.T]
    p=calibrated_prob(z['logits'],data)
    assert (np.diff(p,axis=1)<=1.e-12).all()
    save(RES/'probability.json',dict(current=data,kinetic=oldcal))
    np.savez(C/'prob-pred.npz',**z)
    freeze('probability',[RES/'probability.json',RES/'choice.lock.json',C/'prob-pred.npz'],n=len(rows))
    print('Probability calibration',data,flush=True)
def screen_intervals(engine,meta):
    rows=assay_rows('interval')
    z=for_rows(export_panel('assay','interval',engine),rows)
    q,known,y,mw=assay_labels(rows)
    assert known.all()
    q=np.clip(q.astype(float),LOW,HIGH)
    residual=np.maximum(np.maximum(z['low']-q,q-z['high']),0.)
    cfg=dict(n=len(rows),rank=int(math.ceil(.9*(len(q)+1))),adjustment=finite90(residual))
    p=calibrated_prob(z['logits'],meta['calibration']['probability'])
    bands=[]
    for col in range(3):
        bins=[]
        index=np.minimum(9,(p[:,col]*10).astype(int))
        for j in range(10):
            sel=(index==j)&(y[:,col]>=0)
            hits=int(y[sel,col].sum())
            bins.append(dict(n=int(sel.sum()),positives=hits))
        bands.append(bins)
    meta['calibration'].update(interval=cfg,diagnostics=bands)
    lo,hi=assay_interval(z,cfg)
    np.savez(C/'interval-pred.npz',**z)
    print('Bounded response calibration',cfg,'width',round(float(np.mean(hi-lo)),4),flush=True)
def legacy_intervals(engine,meta):
    oldrows=history('cal')
    out=for_rows(export_panel('legacy','cal',engine),oldrows)
    y=np.array([r['y'] for r in oldrows])
    meta['quantiles']={}
    for end,mask in task_masks(oldrows).items():
        a=out[end+'_features'][mask]
        scales=scale_for(a,meta['scales'][end])
        g=interval_features(a,end,out[end+'_mix'][mask])
        error=np.abs(y[mask]-out[end+'_pred'][mask])/scales
        item=quantiles([r for r,sel in zip(oldrows,mask) if sel],error,g)
        meta['quantiles'][end]=item
        print('Legacy calibration',end,[(k,v['n'],round(v['q'],4)) for k,v in item.items()])
    np.savez(C/'legacy-cal.npz',**out)
def thermal_calibration(engine,meta):
    index,mat,items,val,curves=dataset('cal')
    spec=meta['thermal']
    est=for_rows(export_panel('thermal','cal',engine),index)['old_water']
    slope=predict_slopes(*mat,spec,dict(np.load(V14/'thermal-fit.npz')))
    e=[];e0=[]
    for r in items:
        a=slope[r['i']]
        w=.03+abs(inverse_k(r['t'])-inverse_k(r['ref']))
        err=offset(a,r['t'],r['ref'],spec['curvature'])-r['y']
        e.append(float(np.max(abs(err)/w)))
        temp=np.r_[r['t'],r['ref']]
        allvals=np.r_[r['v'],r['anchor']]
        yhat=est[r['i']]+offset(a,temp,ROOM,spec['curvature'])
        e0.append(float(np.max(abs(yhat-allvals))))
    p=list(pairs(items))
    e2=[float(np.max(abs(second_prediction(r,slope[r['i']],spec['retain'])-r['v'])/distances(r))) for r in p]
    def threshold(data,series):
        m=pair_stat(series,data,max)
        return finite90(list(m.values())) if len(m)>=9 else None
    calibration=dict(n=len(index),relative_q=threshold(e,items),absolute_q=threshold(e0,items),
                     pair_n=len({r['i'] for r in p}),pair_q=threshold(e2,p))
    spec['calibration']=calibration
    print('Temperature calibration',calibration,flush=True)
def intervals():
    for name in ['inputs','choice','probability']:check(name)
    if (RES/'calibration.lock.json').exists():raise FileExistsError('Fitted intervals')
    meta=load(RES/'configuration.json')
    meta['calibration']=dict(probability=load(RES/'probability.json')['current'])
    engine=Readouts(parent_model(),V14,meta)
    screen_intervals(engine,meta)
    legacy_intervals(engine,meta)
    thermal_calibration(engine,meta)
    meta['choice_sha256']=sha(RES/'choice.lock.json')
    save(V14/'model.json',meta)
    loaded=Readouts(engine.base,V14)
    save(RES/'calibration.json',dict(temperature=meta['thermal']['calibration'],screen=meta['calibration'],legacy=meta['quantiles']))
    freeze('calibration',[V14/'model.json',RES/'calibration.json',RES/'probability.lock.json',C/'legacy-cal.npz',C/'interval-pred.npz'],
           declared_coverage=.90,thresholds=TARGETS)
    print('Saved model',sha(V14/'model.json'),flush=True)
if __name__=='__main__':
    {'prob':probability,'interval':intervals}[sys.argv[1]]()
