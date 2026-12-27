"""Per-identity evaluation of held-out series. No temperature point is an independent molecule."""
from stats14 import *
from panels14 import *
from second_fit import pairs,second_prediction,pair_stat,distances,dataset
from molsol.temperature import inverse_k,offset,predict_slopes,ROOM
def metrics(rows,errors,baseline,halves):
    agg=lambda err:pair_stat(rows,[float(abs(e).mean()) for e in err])
    e,b=agg(errors),agg(baseline)
    a=np.array(list(e.values()));prior=np.array(list(b.values()))
    diff=a-prior
    result=dict(curves=len(rows),points=sum(len(ee) for ee in errors),molecules=len(a),
        mae=float(a.mean()),baseline=float(prior.mean()),delta=float(diff.mean()),ci=paired_mean(list(e.keys()),diff))
    if halves is not None:
        covered=[(abs(d)<=h+1.e-7) for d,h in zip(errors,halves)]
        average=lambda vals:float(np.mean(list(pair_stat(rows,vals).values())))
        result.update(coverage=average([m.mean() for m in covered]),
                      simultaneous=float(np.mean(list(pair_stat(rows,[v.all() for v in covered],min).values()))),
                      width=average([2*float(np.mean(h)) for h in halves]))
    return result
def run(engine):
    index,mat,items,val,curves=dataset('test')
    thermal=engine.meta['thermal']
    cache=C/'blind-thermal.npz'
    if not cache.exists():
        z=export_panel('thermal','test',engine)
        np.savez(cache,**z)
    z=for_rows(dict(np.load(cache)),index)
    est=z['old_water']
    slope=predict_slopes(*mat,thermal,dict(np.load(V14/'thermal-fit.npz')))
    cal=thermal['calibration']
    assert len(index)==435 and len(items)==770
    one=[];base=[];d=[];absolute=[];blank=[];abswidth=[]
    table=[]
    for r in items:
        i=r['i']
        pred=offset(slope[i],r['t'],r['ref'],thermal['curvature'])
        one.append(pred-r['y']);base.append(-r['y'])
        d.append((.03+abs(inverse_k(r['t'])-inverse_k(r['ref'])))*cal['relative_q'])
        temp=np.r_[r['t'],r['ref']];truth=np.r_[r['v'],r['anchor']]
        absolute.append(est[i]+offset(slope[i],temp,ROOM,thermal['curvature'])-truth)
        blank.append(est[i]-truth)
        abswidth.append(np.full(len(temp),cal['absolute_q']))
    pair=list(pairs(items))
    two=[];before=[];pairwidth=[]
    sub={k:[[],[],[],[]] for k in ('interpolation','extrapolation')}
    for r in pair:
        a=slope[r['i']]
        pred=second_prediction(r,a,thermal['retain'])-r['v']
        y=offset(a,r['t'],r['ref'],thermal['curvature'])-r['y']
        half=distances(r)*cal['pair_q'] if cal['pair_q'] is not None else np.zeros_like(y)
        two.append(pred);before.append(y);pairwidth.append(half)
        inner=(r['t']>min(r['ref'],r['other']))&(r['t']<max(r['ref'],r['other']))
        for name,sel in [('interpolation',inner),('extrapolation',~inner)]:
            if not sel.any():continue
            for target,item in zip(sub[name],[r,pred[sel],y[sel],half[sel]]):target.append(item)
    scores=dict(one_measurement=metrics(items,one,base,d),estimated=metrics(items,absolute,blank,abswidth),
                two_measurements=metrics(pair,two,before,pairwidth if cal['pair_q'] is not None else None))
    for name,(series,pred,base,width) in sub.items():
        if series:scores[name]=metrics(series,pred,base,width if cal['pair_q'] is not None else None)
    for name,v in scores.items():
        print('thermal',name,v,flush=True)
        table.append(dict(scenario=name,**{k:y for k,y in v.items() if k!='ci'},ci_low=v['ci'][0],ci_high=v['ci'][1]))
    save(RES/'thermal-report.json',scores)
    write(RES/'temperature.csv',table)
