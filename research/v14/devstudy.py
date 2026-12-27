"""Pre-calibration model selection on the development lane only."""
from base14 import *
from parent14 import get, ENDS
from molsol.screen_math import GRID,LOW,HIGH,logistic,quantile,score_mass
from scipy.stats import rankdata
from scipy.special import logit
SEEDS=(147,421,982)
def auc(y,s):
    ok=y>=0
    p=y[ok]==1;n=int(p.sum());m=int(len(p)-n)
    if n*m==0:return None
    return float((rankdata(s[ok])[p].sum()-n*(n+1)/2)/(n*m))
def rank(y,s):
    if len(y)<2:return None
    return float(np.corrcoef(rankdata(y),rankdata(s))[0,1])
def pool(tags):
    raw=collections.defaultdict(list)
    for tag in tags:
        with np.load(TRIAL/(tag+'-dev.npz')) as z:
            for k in z:raw[k].append(z[k])
    return {k:np.mean(v,axis=0,dtype=float) for k,v in raw.items()}
def hmetrics(q,valid,labels,z):
    l=z['logits'];p=logistic(l)
    a=[auc(y,v) for y,v in zip(labels.T,l.T)]
    val=dict(auc1=a[0],auc10=a[1],auc30=a[2],
            brier=float(((p-labels)**2)[labels>=0].mean()),
            err=float(abs(z['q']-q)[valid].mean()),corr=rank(q[valid],z['q'][valid]))
    if 'mass' in z:
        mass=z['mass']
        med=quantile(mass,.5);lo=quantile(mass,.05);hi=quantile(mass,.95)
        err=abs(med-q);iscore=hi-lo+20*np.maximum(lo-q,0)+20*np.maximum(q-hi,0)
        val.update(mae50=float(err[valid].mean()),rho=rank(q[valid],med[valid]),iscore=float(iscore[valid].mean()),
                   width=float((hi-lo)[valid].mean()),cover=float(((q>=lo-1.e-6)&(q<=hi+1.e-6))[valid].mean()))
    return val
def groups():
    family={k:[f'{k}-{s}' for s in SEEDS] for k in ['low','finger','diverse','cold_rank']}
    family['warm']=family['low']+family['finger']+family['diverse']
    family['basic']=family['warm']+family['cold_rank']
    family['law']=sorted(p.stem for p in TRIAL.glob('law*.json') if 'cold' not in p.stem)
    family['mixed']=family['law']+['law1-cold_rank-982']
    family['updated']=family['law']+['finger-421','low-982','diverse-147']
    family['small']=['law1-low-147','law3-finger-982','law1-diverse-982','law2-diverse-421']
    family['atom']=sorted(p.stem for p in TRIAL.glob('atom*.json'))
    if family['atom']:
        family['total']=family['law']+family['atom']
        family['allnet']=family['updated']+family['atom']+family['cold_rank']
    return {k:v for k,v in family.items() if v}
def describe():
    guard()
    q,ok,y,mw=assay_labels(assay_rows('dev'))
    cohorts=groups()
    for name,g in cohorts.items():
        z=pool(g)
        metrics=hmetrics(q,ok,y,z)
        print(name,len(g),' '.join(f'{k} {metrics[k]:.5f}' for k in ['auc10','brier','err','corr','mae50','iscore','cover'] if k in metrics))
    for m in ['updated','total'] if 'total' in cohorts else ['updated']:
        z=pool(cohorts[m])
        c=np.load(TRIAL/'boost-center-dev.npy');t=np.load(TRIAL/'boost-q-dev.npy')
        mass_center=np.nan_to_num(score_mass(z['mass'],mw)[:,1],nan=.5)
        p=z['logits'][:,1]
        for name,other in [('tree',c),('cdf',logit(mass_center.clip(.00001,.99999)))]:
            print(m,name,'center',[(v,round(auc(y[:,1],(1-v)*p+v*other),5)) for v in (0,.1,.2,.35,.5,1.)])
        a=quantile(z['mass'],.5)
        for name,other in [('tree',t),('direct',z['q'])]:
            print(m,name,'Q blend',[(v,round(float(abs((1-v)*a+v*other-q).mean()),5)) for v in (0,.1,.2,.35,.5,1.)])
    old=get('legacy','dev')
    entries=history('dev');target=np.array([r['y'] for r in entries])
    for j,task in enumerate(TASKS):
        mask=np.array([r['task']==task for r in entries])
        parts=[old['pred'][:,j]]
        for g in ['warm','cold_rank','law','atom']:
            if g not in cohorts:continue
            pred=pool(cohorts[g])['base']
            parts.append(np.sum(old['mix']*pred,axis=1) if j==1 else pred[:,j])
        print(task,'old, warm, cold, law, atom MAE',*[round(float(abs(p-target)[mask].mean()),4) for p in parts])
if __name__=='__main__':describe()
