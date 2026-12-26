"""Update the exact 1.1 dual by solving for a correction at the old coefficients.
A structured option adds independent covariance only within the new measurement domain.
The chemistry transforms, prior and legacy kernel are unchanged.
"""
import gc,time
import torch
from threadpoolctl import threadpool_limits
from .base import *
from .panels import DEV,get_set,truth
from molsol.kernel import represent,prior,mixed
from molsol.predict import archive

def kern(a,q):
    d,h,b,p=a
    x,z,c,u=q
    tt=b@c.T
    k=.40*tt/(b.sum(1,keepdim=True)+c.sum(1)-tt).clamp_min(1)
    k+=1.
    for v,w,fac,amp in [(d,x,.12,.48),(h,z,.15,.65),(p,u,.23,.45)]:
        dot=v@w.T
        k+=fac*dot/v.shape[1]
        dd=((v*v).sum(1,keepdim=True)+(w*w).sum(1)-2*dot).clamp_min(0)
        k+=amp/(1.+(.7/v.shape[1])*dd)
    return k

def gpu_repr(x,state,device):
    return [torch.tensor(a,dtype=torch.float32,device=device) for a in represent(x[0],x[1],x[3],state)]

def gram(F):
    n=len(F[0])
    k=torch.empty((n,n),dtype=torch.float32,device=F[0].device)
    for j in range(0,n,320):
        k[j:j+320].copy_(kern([f[j:j+320] for f in F],F))
    return k
def correction(A,initial,target,diag,n0,factor):
    # The RHS is evaluated in fp64. Iterate refinement against the same stored kernel.
    n=len(initial)
    a=A.clone()
    if factor:a[n0:,n0:]*=1.+factor
    a.diagonal().add_(diag.float())
    L,status=torch.linalg.cholesky_ex(a,check_errors=False)
    if int(status)!=0:raise ArithmeticError(f'Non-positive pivot {status}')
    del a
    def multiply(v):
        parts=[]
        for start in range(0,n,512):
            end=min(n,start+512)
            k=A[start:end].double()
            if factor and end>n0:k[max(n0-start,0):,n0:]*=1+factor
            parts.append(k@v)
        return torch.cat(parts)+diag*v
    alpha=initial.clone()
    for _ in range(3):
        dy=target-multiply(alpha)
        delta=torch.cholesky_solve(dy[:,None].float(),L).flatten().double()
        alpha+=delta
        if float(dy.abs().max())<1.e-7:break
    residual=float((target-multiply(alpha)).abs().max())
    del L
    assert residual<1e-5,residual
    return alpha,residual

def predict(F,q,coef,n0,factor):
    out=[]
    for i in range(0,len(q[0]),240):
        v=kern([a[i:i+240] for a in q],F)
        if factor:v[:,n0:]*=1+factor
        out.append((v.double()@coef).cpu().numpy())
    return np.concatenate(out)

def run():
    if (RESULTS/'decision.lock.json').exists():raise RuntimeError('locked')
    gate_lock('split.lock')
    check_parent()
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(5)
    if dev=='cuda':
        torch.cuda.set_per_process_memory_fraction(.76)
        torch.backends.cuda.matmul.allow_tf32=False
    state=dict(np.load(TUNED/'spatial_append.npz'))
    d0,x0,y0=replay()
    n0=len(y0)
    q={}
    for k in DEV:
        xx=get_set(k)[1]
        q[k]=(gpu_repr(xx,state,dev),prior(xx[0])@state['beta'],truth(k))
    parent=np.asarray(state['alpha'],'d')
    assert len(parent)==n0
    oldreg=np.r_[np.full(4923,float(state['reg'])),np.full(1173,.23)]
    def T(x):return torch.tensor(x,dtype=torch.float64,device=dev)
    report=dict(n0=n0,parent=sha256(TUNED/'spatial_append.npz'),device=dev,cases=[])
    for expanded in (False,True):
        if not expanded:
            F=gpu_repr(x0,state,dev)
            yy=y0
            prior_y=prior(x0[0])@state['beta']
            init=T(parent)
        else:
            tr,xn=new_data('train')
            yn=new_y('train')
            F=[torch.cat([a,b]) for a,b in zip(gpu_repr(x0,state,dev),gpu_repr(xn,state,dev))]
            yy=np.r_[y0,yn]
            prior_y=prior(np.vstack([x0[0],xn[0]]))@state['beta']
            init=T(np.r_[parent,np.zeros(len(yn))])
            report.update(n=len(yy),n_new=len(yn))
            del xn
        t0=time.time()
        A=gram(F)
        print('Kernel',tuple(A.shape),round(time.time()-t0,2),'s',flush=True)
        yy=T(yy-prior_y)
        if not expanded:
            initial=np.concatenate([(A[i:i+300].double()@init).cpu().numpy() for i in range(0,n0,300)])
            err=abs(initial+oldreg*parent-yy.cpu().numpy())
            report.update(legacy_equation_max_residual=float(err.max()))
            ref=represent(x0[0],x0[1],x0[3],state)
            expected=mixed([a[:20] for a in ref],ref)
            km=np.max(abs(expected-A[:20].cpu().numpy()))
            report['kernel_max_diff']=float(km)
            print('Original equation residual',err.max(),'kernel tolerance',km,flush=True)
            assert km<.0001 and err.max()<.01
            del ref
        # Fixed, source-blind attenuation based on magnitude of parent duals, plus explicit unit flags.
        flags=np.where(d0.unit_flag,10.,1.)
        atten=np.sqrt(1+(parent/3.0)**2)
        reg=oldreg*flags
        choices=([('units',reg,0.),('robust',reg*atten,0.),('smooth',1.8*reg*atten,0.)] if not expanded else
                 [(name,np.r_[reg*atten,lam/np.asarray(tr.quality,'d')],f) for name,lam,f in
                   [('joint',.52,0.),('domain',.65,.8),('domain_smooth',1.6,1.25)]])
        for name,pen,factor in choices:
            p,res=correction(A,init,yy,T(pen),n0,factor)
            val={k:scores(y,predict(F,x,p,n0,factor)+trend) for k,(x,trend,y) in q.items()}
            rec=dict(name=name,new=expanded,factor=factor,delta_l2=float(torch.linalg.norm(p-init)),
                     residual_max=res,validation=val)
            report['cases'].append(rec)
            print(name,round(res,9),{k:round(v['mae'],5) for k,v in val.items()},flush=True)
            np.savez(CACHE/f'kernel_{name}.npz',alpha=p.cpu().numpy(),factor=factor,reg=pen)
            dump(RESULTS/'kernel.json',report)
        del A,F
        gc.collect()
        if dev=='cuda':torch.cuda.empty_cache()
    report['peak_mib']=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0
    dump(RESULTS/'kernel.json',report)
if __name__=='__main__':
    with threadpool_limits(5):run()
