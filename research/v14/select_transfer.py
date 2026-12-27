"""Robust transfer selection. Keep parent predictions whenever development evidence is weak."""
from devstudy import *
from split import stable
def study():
    guard()
    old=get('legacy','dev')
    levels=np.load(OLD/'cache/dev_ensemble.npz')['point']
    assert abs(old['pred'][:,0]-levels[:,0]).max()<1.e-4
    rows=history('dev')
    y=np.array([r['y'] for r in rows])
    folds=np.array([int(stable('audit/'+r['scaffold'])*5) for r in rows])
    results=[];selections={}
    for j,task in enumerate(TASKS):
        ok=np.array([r['task']==task for r in rows])
        target=y[ok]
        p=levels[ok,j] if j!=3 else old['pred'][ok,j]
        k=np.load(TRIAL/('kernel-'+task+'-dev.npz'))
        def score(pr):
            err=pr-target
            mae=float(abs(err).mean())
            tail=float(abs(err[target<=-5]).mean())
            rmse=float(np.sqrt((err**2).mean()))
            rho=rank(pr,target)
            return dict(mae=mae,tail=tail,rmse=rmse,rho=rho,
                        criterion=.83*mae+.07*tail+.10*rmse+.12*(1-rho))
        for a in [0.,.15,.30,.45]:
            for safe in ([False,True] if a else [False]):
                w=(np.clip((p+5.4)/1.3,0,1) if safe else np.ones(len(p)))*a
                pr=p+w*np.clip((k['v6-r18']+k['v25-r18'])/2-p,-1.,1.)
                delta=abs(pr-target)-abs(p-target)
                split=np.array([delta[folds[ok]==i].mean() for i in range(5)])
                results.append(dict(endpoint=task,weight=a,protect=safe,**score(pr),
                               wins=int((split<0).sum()),worst_fold=float(split.max())))
        opt=[s for s in results if s['endpoint']==task]
        parent=opt[0]
        eligible=[v for v in opt if v['wins']>=3 and v['mae']<parent['mae'] and v['criterion']<parent['criterion']-.0005]
        best=min([parent]+eligible,key=lambda v:v['criterion'])
        selections[task]=best
        print(task,'base',*[round(parent[k],4) for k in ('mae','tail','rho','criterion')],best)
    write(RES/'legacy-blend.csv',results)
    save(RES/'legacy-selection.json',selections)
    q,ok,y,mw=assay_labels(assay_rows('dev'))
    s=pool(load(RES/'groups.json')['fusion'])
    m=quantile(s['mass'],.5)
    print('Q blend',[(a,round(float(abs(q-(1-a)*m-a*s['q']).mean()),6)) for a in [0.,.1,.2,.3,.4,.5,.6,1.]])
    for t in (.05,.075,.10,.125,.15):
        lo=quantile(s['mass'],t);hi=quantile(s['mass'],1.-t)
        cost=hi-lo+20*np.maximum(lo-q,0)+20*np.maximum(q-hi,0)
        print('CQR',t,round(float(cost.mean()),4),round(float(((q>=lo-1e-6)&(q<=hi+1e-6)).mean()),4),round(float((hi-lo).mean()),4))
if __name__=='__main__':study()
