"""S0 support-aware follow-up after the first audit. Do not access test outcomes here."""
from calibrate import *
from molsol.adaptive import paired_transfer
from molsol.kernel import scale as standard
from molsol.endpoint_math import sigmoid
import hashlib
def design(x,mean,sd):
    return np.column_stack([np.ones(len(x)),((x.astype(float)-mean)/sd).clip(-5,5)])
def split(d):
    def fold(a):
        s=a.key if a.scaffold in ('<acyclic>','c1ccccc1') else a.scaffold
        return int(hashlib.sha256(('s0-fold/'+s).encode()).hexdigest()[:12],16)%5
    return np.array([fold(r) for r in d.itertuples()])
def difference(x,y,lam):
    p=np.zeros(x.shape[1])
    prior=np.diag([.01]+[lam]*(x.shape[1]-1))
    for _ in range(18):
        w=1./np.maximum(1.,np.abs(x@p-y)/.15)
        p=np.linalg.solve((x.T*w)@x+prior,(x.T*w)@y)
    return p
def domain(x,y,lam):
    # Equal total positive and negative weight irrespective of source volume.
    w=np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
    def obj(co):
        z=x@co
        l=np.sum(w*(np.logaddexp(0,z)-y*z))+.5*lam*np.sum(co[1:]**2)
        g=x.T@(w*(sigmoid(z)-y))+lam*np.r_[0.,co[1:]]
        return l,g
    fit=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
    if not fit.success:raise ArithmeticError(fit.message)
    return fit.x
def tune():
    guard=DEST/'support.json'
    if guard.exists():raise FileExistsError('S0 follow-up already locked')
    check();check('decisions');check('model')
    df=lane('fit')
    rows=df[(df.rel=='=')&df.task.isin(['intrinsic','solution','buffer'])].reset_index(drop=True)
    y=(rows.task=='intrinsic').astype(float).to_numpy()
    x,=arrays(rows,('desc',))
    water=df[df.task=='water'].set_index('key').y
    delta=rows.y.values-rows.key.map(water).to_numpy()
    assert np.array_equal(np.isfinite(delta),y==1) and rows.key.is_unique
    fold=split(rows)
    cv=[]
    for lam in [3.,30.,300.,3000.,30000.]:
        errors=[];losses=[]
        for j in range(5):
            tr=fold!=j
            xc=design(x,*standard(x[tr]))
            active=tr&(y==1)
            hold=(~tr)&(y==1)
            beta=difference(xc[active],delta[active],lam)
            clf=domain(xc[tr],y[tr],lam)
            errors.extend(abs(delta[hold]-xc[hold]@beta))
            zz=xc[~tr]@clf; yy=y[~tr]
            loss=np.logaddexp(0,zz)-yy*zz
            losses.append(.5*(loss[yy==1].mean()+loss[yy==0].mean()))
        cv.append(dict(ridge=lam,paired_mae=np.mean(errors),domain_logloss=np.mean(losses)))
    m,s=standard(x)
    a=design(x,m,s)
    bd=min(cv,key=lambda r:r['paired_mae'])['ridge']
    bc=min(cv,key=lambda r:r['domain_logloss'])['ridge']
    beta=difference(a[y==1],delta[y==1],bd)
    classifier=domain(a,y,bc)
    print('support CV',cv,flush=True)
    state=dict(parent=sha256(DEST/'model.json'),features=NAMES,mean=m.tolist(),sd=s.tolist(),
               domain=classifier.tolist(),delta=beta.tolist(),n_pairs=int(y.sum()),n_comparison=int((y==0).sum()),
               delta_ridge=bd,domain_ridge=bc,folds=5)
    model=Ensemble(DEST,load(DEST/'model.json'),resolve_device('auto')[0])
    def assess(which):
        sample=lane(which)
        q=sample[sample.task=='intrinsic'].copy()
        raw=raw_results(q,model,ends=('auto','intrinsic'),calibrated=True)
        x,=arrays(q,('desc',))
        d=raw['intrinsic']
        values=paired_transfer(x,raw['auto']['pred'],d['pred'],d['scale'],state)
        return q,d,values
    q,d,(p,sc,w,proxy,change)=assess('dev')
    before=measure(q.y.values,d['pred'])
    after=measure(q.y.values,p)
    state['enabled']=after['mae']<=before['mae']+.02
    state['risk_cut']=float(np.quantile(sc,.8))
    record=dict(folds=cv,dev_direct=before,dev_transfer=after,mean_support=float(w.mean()),enabled=state['enabled'],
                paired_abs_difference=float(abs(delta[y==1]).mean()),fraction_near_equal=float((abs(delta[y==1])<.01).mean()))
    print('Decision',record,flush=True)
    dump(OUT/'support-dev.json',record)
    dump(OUT/'support-choice.json',state)
    seal('support-decision',[BASE/'support.md',BASE/'support.py',APP/'molsol/adaptive.py',OUT/'support-dev.json',
           OUT/'support-choice.json',C/'qdb-new.csv',C/'QDB257.zip',OUT/'model.lock.json'])
    q,d,(p,sc,w,proxy,change)=assess('cal')
    state['calibration']=grouped_quantile(abs(q.y.values-p)/sc,q.scaffold.values)
    dump(guard,state)
    print('calibrated',state['calibration'])
    seal('support',[guard,OUT/'support-decision.lock.json'])
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):tune()
