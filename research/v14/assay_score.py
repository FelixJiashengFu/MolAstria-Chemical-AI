"""Reserved screen and independent cross-protocol assay report. Output labels remain private."""
from panels14 import *
from stats14 import *
from molsol.screen_math import logistic,quantile,LOW,HIGH
from molsol.readouts14 import calibrated_prob,assay_interval
def matched(rows,engine):
    names=engine.meta['continued']
    models=[dict(np.load(BASE/'controls'/(name+'.npz'))) for name in names]
    from molsol.endpoint_nets import transform
    batches=[]
    for i in range(0,len(rows),256):
        x,b,h=axy([r['idx'] for r in rows[i:i+256]])
        info=predictions(transform(x,b,h,engine.base.stats),x[:,NAMES.index('MolWt')],models)
        batches.append(dict(matched=info['logits'],matched_med=quantile(info['mass'],.5)))
    return stack(batches)
def analyze(lane,z,rows,engine):
    q,valid,y,mw=assay_labels(rows)
    q=q.astype(float)
    q[np.isclose(q,LOW,atol=2.e-7,rtol=0.)]=LOW
    q[np.isclose(q,HIGH,atol=2.e-7,rtol=0.)]=HIGH
    logmass=3+np.log10(mw.astype(float))
    scores={k:z['old_'+k]+logmass for k in ('auto','buffer','kinetic')}
    cal=engine.meta['calibration']
    p=calibrated_prob(z['logits'],cal['probability'])
    assert np.all(np.diff(p,axis=1)<=1.e-10) and np.isfinite(p).all()
    lo,hi=assay_interval(z,cal['interval'])
    assert np.all((lo<=z['point'])&(z['point']<=hi)&(lo>=LOW)&(hi<=HIGH))
    pr=load(RES/'probability.json')['kinetic']
    groups=np.array([r['scaffold'] for r in rows])
    unknown=np.array([r['old_scaffold']=='0' for r in rows])
    answer=dict(n=len(rows),scaffolds=len(set(groups)),novel=int(unknown.sum()),thresholds={})
    cold={k:z[k] for k in ['cold','only','continued','matched']}
    bs=[];tables=[];reliability=[];confidence=[]
    for i,t in enumerate(THRESHOLDS):
        m=y[:,i]>=0
        yy=y[m,i].astype(float)
        one={k:v[m] for k,v in scores.items()}
        one.update({k:v[m,i] for k,v in cold.items()})
        one['model']=z['logits'][m,i]
        if t==10:one['tree']=z['tree'][m]
        probabilities=dict(model=p[m,i],kinetic=logistic(one['kinetic']*pr[i]['slope']+pr[i]['offset']),
                           constant=np.full(len(yy),pr[i]['rate']),raw=logistic(one['model']))
        one['constant']=probabilities['constant'];one['raw']=one['model']
        report={}
        for k,s in one.items():
            info,bins=score_class(yy,s,probabilities.get(k))
            report[k]=info
            tables.append(dict(panel=lane,threshold_mg_L=int(t),model=k,unknown=int((~m).sum()),
                           **{r:info.get(r,'') for r in ('n','positive','prevalence','auc','ap','brier','nll','ece')}))
            reliability.extend([dict(panel=lane,threshold_mg_L=int(t),model=k,**b) for b in bins])
        answer['thresholds'][str(int(t))]=report
        if t==10.:
            main={k:one[k] for k in ('model','kinetic','auto','buffer','matched','continued','only','cold','tree')}
            ci,cold_ci=auc_boot(groups[m],yy,main)
            answer['bootstrap']=ci
            answer['warm_minus_matched']=dict(delta=float(report['continued']['auc']-report['matched']['auc']),ci=cold_ci)
            answer['novel_result']=score_class(yy[unknown[m]],one['model'][unknown[m]],p[m,i][unknown[m]])[0]
            for k,c in ci.items():
                bs.append(dict(panel=lane,comparator=k,auc=c['auc'],ci_low=c['interval'][0],ci_high=c['interval'][1],
                               delta=c['difference'],delta_low=c['delta_ci'][0],delta_high=c['delta_ci'][1],resamples=REPS))
            for name,select in [('low',p[m,i]<=.2),('middle',(p[m,i]>.2)&(p[m,i]<.8)),('high',p[m,i]>=.8)]:
                if np.any(select):
                    confidence.append(dict(panel=lane,band=name,n=int(select.sum()),predicted=float(p[m,i][select].mean()),
                                           observed=float(yy[select].mean()),positives=int(yy[select].sum())))
    answer['confidence']=confidence
    b=q[valid];p0=np.clip(z['old_kinetic'][valid]+6,LOW,HIGH)
    answer['q']=dict(known=int(valid.sum()),unresolved=int((~valid).sum()),
        model=real(b,z['point'][valid],lo[valid],hi[valid],1.),
        kinetic=real(b,p0,tail_cut=1.),matched=real(b,z['matched_med'][valid],tail_cut=1.),
        cold=real(b,z['cold_q'][valid],tail_cut=1.),
        delta_ci=paired_mean(groups[valid],abs(b-z['point'][valid])-abs(b-p0)))
    print('Screen',lane,'primary',answer['bootstrap']['model'],answer['bootstrap']['kinetic'],
          'clipped',answer['q']['model'],flush=True)
    return answer,dict(thresholds=tables,bins=reliability,auc_ci=bs,confidence=confidence)
def run(engine):
    merged={};data=collections.defaultdict(list)
    for lane in ('test','external'):
        label=assay_rows(lane)
        cache=C/f'blind-{lane}.npz'
        if not cache.exists():
            z=for_rows(export_panel('assay',lane,engine,holdout=True),label)
            z.update(matched(label,engine))
            np.savez(cache,**z)
        else:z=for_rows(dict(np.load(cache)),label)
        result,flat=analyze(lane,z,label,engine)
        merged[lane]=result
        for k,v in flat.items():data[k]+=v
    save(RES/'assay-report.json',merged)
    for k,records in data.items():write(RES/(k+'.csv'),records)
