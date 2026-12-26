"""Choose the structure-only forecaster on the development lane. No calibration or test fitting."""
from data import *
from scipy.optimize import minimize,lsq_linear
from molsol.endpoint_math import ENDPOINTS,LINK,sigmoid,signals,component_predictions,interval_scale,mixing
from molsol.endpoint_kernel import similarity,packed_vectors
from rdkit import rdBase
import shutil,sys,collections
from threadpoolctl import threadpool_limits

FAMILIES=('exact','limits','balance','polar','finger')
SEEDS=(137,471,923)
KERNEL='krr'
TREE='tree'
DEST=APP/'.models/v13'
def scores(y,p,penalty=.12):
    e=p-y
    a=np.sqrt(e*e+.0025)
    value=(1-penalty)*a.mean()+.18*np.sqrt((e**2).mean())
    return value+penalty*(a[y<=-5].mean() if (y<=-5).sum()>=8 else a.mean())
def choose(df,mu):
    # Smooth convex weights with a modest regularizer and bounded offset.
    weights=[]
    offsets=[]
    for k,task in enumerate(TAGS):
        mask=(df.task==task).values
        y=df.y.values[mask]
        z=mu[mask,:,k]
        prior=np.r_[np.full(len(FAMILIES),.55/len(FAMILIES)),.30,.15]
        def loss(theta):
            w=theta[:-1];c=theta[-1]
            return scores(y,z@w+c)+.026*np.sum((w-prior)**2)+.85*c**2
        out=minimize(loss,np.r_[prior,0.],method='SLSQP',bounds=[(0.,1.)]*len(prior)+[(-.18,.18)],
                    constraints=dict(type='eq',fun=lambda t:t[:-1].sum()-1.),options={'ftol':1.e-11,'maxiter':500})
        assert out.success
        w=np.maximum(out.x[:-1],0.)
        weights.append(w/w.sum())
        offsets.append(float(out.x[-1]))
    return np.stack(weights,1).tolist(),offsets

def choose_route(df,combined,dom):
    # Auto is a convenience when no assay is specified. Never route to intrinsic or kinetic.
    water=(df.task=='water').values
    other=df.task.isin(['buffer','solution']).values
    y=df.y.to_numpy()
    opts=[]
    for slope in (.55,1.,1.6,2.5):
        for off in (-.6,0.,.6):
            for buff in (.5,.7,.8,.9):
                conf=dict(slope=slope,offset=off,buffer=buff)
                p=(combined*mixing('auto',dom,conf)).sum(1)
                score=.5*scores(y[water],p[water])+.5*scores(y[other],p[other])
                opts.append((score,conf))
    return min(opts,key=lambda o:o[0])[1]

def domain_masks(df):
    return {'auto':df.task.isin(['water','solution','buffer']).to_numpy(),
            **{ep:(df.task==ep).to_numpy() for ep in ENDPOINTS[1:]}}
def lookup(ref,df):
    bank=np.load(WORK/'bank.npz')
    refs=packed_vectors(bank['b'])
    tasks=bank['task']
    assert np.array_equal(tasks,target(ref))
    b,=arrays(df,('bits',))
    same={p:np.isin(tasks,LINK[p]) for p in ENDPOINTS}
    maximum={ep:[] for ep in ENDPOINTS}
    seen={ep:set(ref.loc[mask,'scaffold']) for ep,mask in same.items()}
    for k in range(0,len(b),128):
        sim=similarity(b[k:k+128],refs)
        for ep in ENDPOINTS:
            maximum[ep].append(sim[:,same[ep]].max(1))
    return {ep:(np.concatenate(maximum[ep]),~df.scaffold.isin(seen[ep]).to_numpy()) for ep in ENDPOINTS}
def coefficients(a,y):
    # Heteroscedastic scale fitted only to dev residual magnitudes.
    # Retain a structural prior where novel skeletons are rare in the development lane.
    center=np.array([.065,.65,.32,.16,.075,.035])
    reg=np.array([.25,.20,.18,.21,.23,.35])
    r=lsq_linear(np.vstack([a,np.diag(np.sqrt(len(a)*reg))]),
                 np.r_[y.clip(0,2.8),np.sqrt(len(a)*reg)*center],
                 bounds=([.02,.20,.10,.03,.025,0.0],[.5,1.65,1.6,.75,.5,.25]))
    assert r.success
    return r.x
def pool():
    groups={}
    for tag in FAMILIES:
        groups[tag]=[f'{tag}-{s}' for s in SEEDS]
    groups[KERNEL]=sorted(p.stem for p in WORK.glob('krr-*.json'))
    groups[TREE]=['tree6x','tree7x']
    assert len(groups[KERNEL])==5
    mu=[];sig=[];dom=[];nnconfig={}
    for kind,files in groups.items():
        mats=[]
        for f in files:
            with np.load(WORK/(f+'-dev.npz')) as z:
                mats.append(z['mu'])
                if kind in FAMILIES:
                    sig.append(z['sd'])
                    dom.append(z['domain'])
                    nnconfig[f]=load(WORK/(f+'.json'))['config']
        mu.append(np.mean(mats,0))
    return groups,nnconfig,np.stack(mu,1),np.mean(sig,0),np.mean(dom,0)
def typed_ref(ref):
    z=ref[['key','smiles','scaffold','task','source','ref','y','assays','ph']].copy()
    z.columns=['key','smiles','scaffold','task','source','lines','logS','assays','ph']
    z['unit_review']=np.where(ref.y.to_numpy()>np.log10(1500/ref.mw.to_numpy()),1,0)
    return z
def choose_all():
    guard_fit()
    groups,nnconfig,mu,sig,dom=pool()
    df=lane('dev')
    fit=lane('fit')
    ref=fit[fit.rel=='='].reset_index(drop=True)
    meta=dict(version='1.3',rdkit=rdBase.rdkitVersion,features=NAMES,heads=list(TAGS),target='log10(mol/L)',families=groups,
       networks=nnconfig,split_hash=sha256(OUT/'split.lock.json'),n_structures=fit.key.nunique(),
       n_samples=len(fit),n_exact=len(ref),n_limits=(fit.rel!='=').sum(),
       encoder=sha256(APP/'.models/pretrained/chemeleon_mp.pt'))
    meta['weights'],meta['bias']=choose(df,mu)
    combo=component_predictions(mu,meta['weights'])+np.array(meta['bias'])
    meta['route']=choose_route(df,combo,dom)
    support=lookup(ref,df)
    comparison={g:devstat(df,mu[:,k,:]) for k,g in enumerate(groups)}
    comparison['ensemble']=devstat(df,combo)
    comparison['settings']=dict(route=meta['route'],weights=meta['weights'],bias=meta['bias'])
    meta['scales']={}
    meta['risk']={}
    comparison['endpoints']={}
    for end,valid in domain_masks(df).items():
        val,feat,_,mix=signals(mu,sig,dom,*support[end],meta,end)
        y=df.y.to_numpy()[valid]
        coef=coefficients(feat[valid],abs(y-val[valid]))
        sc=interval_scale(feat[valid],coef)
        meta['scales'][end]=coef.tolist()
        meta['risk'][end]=np.quantile(sc,.80)
        met=measure(y,val[valid])
        comparison['endpoints'][end]=met
        print(end,met,coef)
    # Store compressed references for same-endpoint retrieval only. Bounds never appear as exact neighbors.
    DEST.mkdir(exist_ok=True,parents=True)
    typed_ref(ref).to_csv(DEST/'references.csv',index=False,float_format='%.12g')
    fit[fit.rel!='='][['key','task']].to_csv(DEST/'limit-keys.csv',index=False)
    for name in ('pca.npz','norm.npz','bank.npz','selected.npy',*[f+'.pt' for f in nnconfig],*[f+'.cbm' for f in groups[TREE]]):
        shutil.copyfile(WORK/name,DEST/name)
    np.save(DEST/'dual.npy',np.mean([np.load(WORK/(f+'.npy')) for f in groups[KERNEL]],0))
    dump(OUT/'development.json',comparison)
    dump(OUT/'choices.json',meta)
    np.savez(C/'dev_ensemble.npz',mu=mu,sig=sig,domain=dom,point=combo)
    return meta
if __name__=='__main__':
    with threadpool_limits(4):
        choose_all()
