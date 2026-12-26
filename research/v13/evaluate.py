"""Evaluate the locked graph model, preserving all test rows and endpoint distinctions."""
from calibrate import *
import time
REPS=10000
PRIMARY={'aq_test':'water','aq_ochem':'water','aq_bigsol':'water','aq_cbio':'intrinsic',
         'epa_test':'water','az':'buffer','recent':'auto','water':'water','chembl_s0':'intrinsic',
         'biogen':'buffer','kin_recent':'kinetic'}
def bootstrap(change,cluster):
    _,ix,cnt=np.unique(np.array(cluster,dtype=str),return_inverse=True,return_counts=True)
    if len(cnt)<2:return dict(n=len(cnt),lo=None,hi=None)
    vals=np.bincount(ix,weights=change)
    rng=np.random.default_rng(20261226)
    means=[]
    for j in range(0,REPS,160):
        pick=rng.integers(0,len(cnt),size=(min(160,REPS-j),len(cnt)),dtype=np.int32)
        means.append(vals[pick].sum(1)/cnt[pick].sum(1))
    lo,hi=np.quantile(np.concatenate(means),[.025,.975])
    return dict(n=len(cnt),lo=lo,hi=hi,macro=np.mean(vals/cnt))
def statistics(y,p,h):
    e=p-y
    a=np.abs(e)
    q=measure(y,p)
    q.update(median_abs=np.median(a),p90=np.quantile(a,.9),within05=(a<=.5).mean(),
        within1=(a<=1).mean(),over2=int((a>2).sum()),coverage=(a<=h).mean(),covered=int((a<=h).sum()),
        width=(2*h).mean(),interval_score=(2*h+20*np.maximum(a-h,0)).mean(),
        r2=1-e@e/np.sum((y-y.mean())**2) if len(y)>1 and np.ptp(y)>0 else None)
    return q
def compare(d):
    y=d.y.to_numpy()
    results={}
    for model,h in [('v12','half12'),('compact','compact_half'),('fast','fast_half'),('v13','half13'),('auto','auto_half')]:
        results[model]=statistics(y,d[model].to_numpy(),d[h].to_numpy())
    change=(abs(d.v13-d.y)-abs(d.v12-d.y)).to_numpy()
    results['delta']=float(change.mean())
    results['scaffolds']=bootstrap(change,d.scaffold)
    results['improved']=(change<0).sum()
    results['worse']=(change>0).sum()
    return results
def forecasts():
    check()
    check('decisions')
    check('model')
    # Do not load a single test outcome before part and version alignment is verified.
    df=index()
    df=df[df.split=='test'].copy().reset_index(drop=True)
    model=Ensemble(DEST,load(DEST/'model.json'),resolve_device('auto')[0])
    if not set(df.key).isdisjoint(model.seen):raise RuntimeError('Training/test identity collision')
    out=raw_results(df,model,calibrated=True)
    for ep,z in out.items():
        df[ep]=z['pred'];df[ep+'_half']=z['half']
        df[ep+'_similarity']=z['near'];df[ep+'_stratum']=z['stratum']
    df['endpoint']=df.panel.map(PRIMARY)
    lim=df.panel=='bound_recent'
    df.loc[lim,'endpoint']=df.loc[lim,'task'].replace({'solution':'auto'})
    assert df.endpoint.notna().all()
    for name,post in [('v13',''),('half13','_half'),('similarity','_similarity')]:
        df[name]=np.array([df.at[j,ep+post] for j,ep in enumerate(df.endpoint)])
    for j,name in enumerate(model.meta['families']):
        df['family_'+name]=[out[ep]['values'][i,j] for i,ep in enumerate(df.endpoint)]
    assert np.isfinite(df.v13).all() and (df.half13>0).all()
    df.to_csv(C/'holdout-forecasts.csv',index=False)
    dump(C/'forecast-lock.json',dict(model=sha256(OUT/'model.lock.json'),predictions=sha256(C/'holdout-forecasts.csv')))
    print('Forecasts',len(df))
def score():
    check()
    lock=load(C/'forecast-lock.json')
    assert sha256(OUT/'model.lock.json')==lock['model'] and sha256(C/'holdout-forecasts.csv')==lock['predictions']
    df=tab(C/'holdout-forecasts.csv')
    labels=lane('test')
    assert np.array_equal(labels.idx,df.idx) and np.array_equal(labels.key,df.key)
    df['y']=labels.y.values
    orig=tab(OLD/'results/paired.csv')
    fresh=tab(C/'reference12.csv').set_index('idx')
    fast=tab(C/'reference10.csv').set_index('idx').loc[df.idx]
    assert np.array_equal(fast.key,df.key)
    df['fast']=fast.fast.to_numpy();df['fast_half']=fast.fast_half.to_numpy()
    for p,d in df.groupby('panel'):
        z=orig[orig.panel==p] if p in TEST else fresh.loc[d.idx]
        assert np.array_equal(z.key,d.key)
        for k in ('v12','half12','compact','compact_half'):
            df.loc[d.index,k]=z[k].to_numpy()
    df.to_csv(OUT/'paired.csv',index=False)
    met={};summary=[];details=[];families={}
    for panel in PRIMARY:
        d=df[df.panel==panel]
        assert (d.rel=='=').all() and len(d)
        q=compare(d)
        met[panel]=q
        summary.append(dict(panel=panel,endpoint=PRIMARY[panel],n=len(d),unique=d.key.nunique(),
                fast=q['fast']['mae'],compact=q['compact']['mae'],v12=q['v12']['mae'],
                v13=q['v13']['mae'],auto=q['auto']['mae'],delta=q['delta'],lo=q['scaffolds']['lo'],hi=q['scaffolds']['hi'],
                rmse12=q['v12']['rmse'],rmse13=q['v13']['rmse'],
                bias12=q['v12']['bias'],bias13=q['v13']['bias'],over2_12=q['v12']['over2'],over2_13=q['v13']['over2'],
                coverage12=q['v12']['coverage'],coverage13=q['v13']['coverage'],width12=q['v12']['width'],width13=q['v13']['width'],
                score12=q['v12']['interval_score'],score13=q['v13']['interval_score']))
        print(panel,len(d),d.endpoint.iloc[0],*[round(q[k]['mae'],4) for k in ['fast','compact','v12','v13','auto']],
              'cover',round(q['v13']['coverage'],3),'width',round(q['v13']['width'],2),flush=True)
        families[panel]={c[7:]:measure(d.y.to_numpy(),d[c].to_numpy()) for c in d.columns if c.startswith('family_')}
        for group,mask in [('all',d.y.notna()),('novel',d.novel),('seen',~d.novel),('low5',d.y<=-5),('low6',d.y<=-6),
                           ('distant',d.similarity<.3),('close',d.similarity>=.6)]:
            g=d[mask]
            if not len(g):continue
            for version,h in [('v12','half12'),('v13','half13'),('auto','auto_half')]:
                details.append(dict(panel=panel,group=group,version=version,**statistics(g.y.to_numpy(),g[version].to_numpy(),g[h].to_numpy())))
    bound=[]
    for (task,rel),g in df[df.rel!='='].groupby(['task','rel']):
        for ver in ('v12','v13'):
            viol=((g[ver]-g.y)*(1 if rel=='<' else -1)).clip(lower=0)
            bound.append(dict(task=task,relation=rel,version=ver,n=len(g),contradictions=int((viol>0).sum()),
                               rate=(viol>0).mean(),mean_violation=viol.mean()))
    pd.DataFrame(summary).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'strata.csv',index=False)
    pd.DataFrame(bound).to_csv(OUT/'bounds.csv',index=False)
    dump(OUT/'evaluation.json',dict(models=met,components=families,rows=len(df),reps=REPS,model=lock['model']))
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):{'predict':forecasts,'score':score}[sys.argv[1]]()
