"""Independent set plus transparent post-1.3a retrospective checks."""
from evaluate import *
from molsol.adaptive import paired_transfer
from zipfile import ZipFile
def qdb():
    check('qdb-predictions')
    forecast=tab(C/'qdb_predictions.csv')
    allrows=tab(C/'qdb-inventory.csv')
    with ZipFile(C/'QDB257.zip') as z:
        def props(k):
            return pd.read_csv(z.open('properties/'+k+'/values'),sep='\t').set_index('Compound Id').a
        a,b=props('logS0a'),props('logS0')
    allrows['y']=allrows.ref.map(a).fillna(allrows.ref.map(b))
    bykey=allrows.groupby('key')
    forecast['y']=forecast.key.map(bykey.y.median())
    forecast['source_rows']=forecast.key.map(bykey.ref.agg('|'.join))
    assert forecast.y.notna().all() and len(forecast)==43 and np.isfinite(forecast.v12).all()
    forecast.to_csv(OUT/'qdb-results.csv',index=False)
    forecast['v13']=forecast.logS
    forecast['direct']=forecast.intrinsic_direct_logS
    forecast['half13']=forecast.upper90-forecast.logS
    forecast['half12']=forecast.upper12-forecast.v12
    forecast['half_direct']=forecast.intrinsic_direct_upper90-forecast.direct
    forecast['support']=forecast.intrinsic_support
    return forecast
def retrospective():
    df=tab(OUT/'paired.csv')
    q=df[df.endpoint=='intrinsic'].copy()
    x,=arrays(q,('desc',))
    cfg=load(DEST/'model.json')
    state=load(DEST/'support.json')
    q['direct']=q.v13
    q['half_direct']=q.half13
    # The only intrinsic calibration quantile in the initial model is equal for both groups.
    s=q.half13.to_numpy()/np.array([cfg['quantiles']['intrinsic']['groups'][k]['selected'] for k in q.intrinsic_stratum])
    p,sc,w,proxy,change=paired_transfer(x,q.auto.to_numpy(),q.direct.to_numpy(),s,state)
    q['support']=w
    if state['enabled']:
        q['v13']=p
        q['half13']=sc*state['calibration']['selected']
    df['initial13']=df.v13
    df['initial_half13']=df.half13
    df.loc[q.index,'v13']=q.v13
    df.loc[q.index,'half13']=q.half13
    df.loc[q.index,'support']=w
    df['auxiliary_transfer']=np.where(df.endpoint=='intrinsic','paired-difference','')
    df.to_csv(OUT/'final-paired.csv',index=False)
    return q
def metrics(d):
    y=d.y.to_numpy()
    scores={k:statistics(y,d[k].to_numpy(),d[h].to_numpy()) for k,h in
        [('v12','half12'),('direct','half_direct'),('v13','half13')]}
    for key in ['v12','direct']:
        diff=abs(d.v13-y)-abs(d[key]-y)
        scores['vs_'+key]=dict(delta=diff.mean(),ci=bootstrap(diff.to_numpy(),d.scaffold))
    scores['support_mean']=d.support.mean()
    return scores
def main():
    check('support');check('support-decision');check('model');check('decisions');check()
    q=qdb()
    prior=retrospective()
    summary={}
    for panel,g in [('qdb',q),*prior.groupby('panel')]:
        summary[panel]={}
        for name,mask in [('all',g.y.notna()),('low_support',g.support<.5),('within_support',g.support>=.5),('low6',g.y<=-6)]:
            if not mask.any():continue
            info=metrics(g[mask])
            summary[panel][name]=info
            print(panel,name,mask.sum(),*[round(info[k]['mae'],4) for k in ('v12','direct','v13')], 'support',round(info['support_mean'],3),
                  'coverage',round(info['v13']['coverage'],3),'width',round(info['v13']['width'],2),'CI',info['vs_v12']['ci'])
    dump(OUT/'transfer.json',summary)
if __name__=='__main__':main()
