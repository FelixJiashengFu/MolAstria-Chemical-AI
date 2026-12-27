"""Grouped training for the water temperature response. No held-out curve selection."""
from base14 import *
from molsol.temperature import inverse_k, thermal_features, thermal_kernel, offset, predict_slopes
from collections import defaultdict
from statistics import median
import hashlib
def dataset(part):
    read_split(part)
    index=[r for r in lines(RES/'thermal-index.csv') if r['part']==part]
    pos={r['idx']:j for j,r in enumerate(index)}
    rows={r['curve']:r for r in lines(RES/'curves.csv') if r['part']==part}
    lab=defaultdict(list)
    for r in lines(C/f'water-{part}.csv'):
        lab[r['curve']].append((float(r['t_K']),float(r['y'])))
    samples=[];slopes=[[] for _ in index];curvatures=[[] for _ in index]
    for key,r in rows.items():
        idx=pos[r['idx']]
        t,y=np.array(lab[key]).T
        ref=float(r['ref_K'])
        a=np.flatnonzero(t==ref).item()
        u=inverse_k(t)
        du=u[:,None]-u[None,:]
        keep=(t[:,None]-t[None,:])>=4.999
        slope=np.median((y[:,None]-y[None,:])[keep]/du[keep])
        slopes[idx].append(slope)
        # Fit a common curvature only from sufficiently broad series.
        if len(t)>=5 and np.ptp(t)>=20.:
            curvatures[idx].append(float(np.polyfit(u,y,2)[0]))
        samples.append(dict(i=idx,id=key,t=t[t!=ref],v=y[t!=ref],y=y[t!=ref]-y[a],ref=ref,anchor=y[a],db=r['db']))
    val=np.array([median(s) for s in slopes])
    curv=np.array([median(s) if s else np.nan for s in curvatures])
    return index,axy([r['idx'] for r in index],'thermal'),samples,val,curv
def aggregate(samples,values,n,func=np.mean):
    groups=defaultdict(list)
    for r,z in zip(samples,values):groups[r['i']].append(z)
    return np.array([func(groups[i]) for i in range(n)])
def metrics(samples,est,cv):
    d=[offset(est[r['i']],r['t'],r['ref'],cv)-r['y'] for r in samples]
    v=aggregate(samples,[abs(z).mean() for z in d],len(est))
    return v
def make_mask(index,rep,n=5):
    # Never split a scaffold. Balance folds by total identities, ties by hash.
    groups=defaultdict(list)
    for j,r in enumerate(index):groups[r['scaffold']].append(j)
    f=np.full(len(index),-1)
    sizes=np.zeros(n)
    for sc,ids in sorted(groups.items(),key=lambda a:(-len(a[1]),hashlib.sha256((str(rep)+a[0]).encode()).hexdigest())):
        fold=int(np.argmin(sizes))
        f[ids]=fold;sizes[fold]+=len(ids)
    return f
def model_for(mats,ids,target,curves,params):
    kind,reg,correction=params
    a=float(np.median(target[ids]))
    c=float(np.nanmedian(curves[ids])) if correction else 0.
    model=dict(intercept=a,curvature=float(np.clip(c,-2.5,2.5)),terms=[])
    state={}
    if kind=='median':return model,state
    kinds=kind.split('+')
    k=0.
    for i,name in enumerate(kinds):
        mat=thermal_features(name,*(v[ids] for v in mats))
        state[f'bank{i}']=mat
        model['terms'].append(dict(kind=name))
        k+=thermal_kernel(name,mat,mat)/len(kinds)
    v=np.clip(target[ids]-a,-2.5,2.5)
    dual=np.linalg.solve(k+np.eye(len(ids))*reg,v)/len(kinds)
    for i in range(len(kinds)):state[f'dual{i}']=dual
    return model,state
def cv():
    guard()
    index,mat,samples,val,curvature=dataset('fit')
    folds=[make_mask(index,k) for k in (0,1,2,3,4)]
    options=[]
    for kind in ('median','linear','phys','all','graph','fingerprint','phys+fingerprint+graph'):
        for reg in ([0.] if kind=='median' else [.25,1.,3.,10.]):
            for adjust in (False,True):options.append((kind,reg,adjust))
    stats=[];runs=[]
    for opt in options:
        errors=[]
        for f in folds:
            sub=np.zeros(len(index))
            for fold in range(5):
                train=np.flatnonzero(f!=fold);dev=np.flatnonzero(f==fold)
                meta,store=model_for(mat,train,val,curvature,opt)
                slopes=predict_slopes(*(v[dev] for v in mat),meta,store)
                full=np.zeros(len(index));full[dev]=slopes
                selected=[s for s in samples if f[s['i']]==fold]
                part=defaultdict(list)
                for r in selected:
                    delta=offset(full[r['i']],r['t'],r['ref'],meta['curvature'])-r['y']
                    part[r['i']].append(abs(delta).mean())
                for i in dev:sub[i]=np.mean(part[i])
            errors.append(sub)
        err=np.array(errors)
        stats.append(dict(method=opt[0],ridge=opt[1],curvature=opt[2],mae=float(err.mean()),fold_repeat_sd=float(err.mean(1).std())))
        runs.append(err.mean(0))
    best=int(np.argmin([s['mae'] for s in stats]))
    # Prefer simpler candidates within one quarter of paired SE of the leader.
    def admissible(i):
        delta=runs[i]-runs[best]
        return delta.mean()<=max(.001,delta.std()/np.sqrt(len(index))*.25)
    which=min([i for i in range(len(stats)) if admissible(i)],key=lambda i:(len(options[i][0].split('+')),int(options[i][0]!='median'),int(options[i][2]),stats[i]['mae']))
    opt=options[which]
    meta,store=model_for(mat,np.arange(len(index)),val,curvature,opt)
    meta.update(method=opt[0],ridge=opt[1],fit_n=len(index),curves=len(samples))
    baseline=metrics(samples,np.zeros(len(index)),0.)
    result=dict(n=len(index),distinct_scaffolds=len(set(r['scaffold'] for r in index)),baseline=float(baseline.mean()),
                slope_summary=np.percentile(val,[5,25,50,75,95]).tolist(),negative=int((val<0).sum()),
                choice=stats[which],best=stats[best],median=stats[0])
    save(RES/'thermal-fit.json',result)
    write(RES/'thermal-cv.csv',stats)
    save(TRIAL/'thermal-model.json',meta)
    # Include support fingerprints. No experimental values are included.
    store['packed']=np.packbits(mat[1],axis=1)
    store['fit_keys']=np.array([r['key'] for r in index])
    np.savez_compressed(TRIAL/'thermal-fit.npz',**store)
    print(result)
if __name__=='__main__':cv()
