"""Train a multi-task kernel and a tree challenger. Fit PCA on exact training structures only."""
from data import *
from molsol.endpoint_nets import transform,P_IDX
from molsol.endpoint_kernel import graph_scores,similarity,packed_vectors,cov,matrix,columns,features_for_trees,boosted
import sys,time,gc,torch
from threadpoolctl import threadpool_limits

def encode_views(df,stats,pca=None):
    x,b,h=arrays(df)
    d,z,_,p=transform(x,b,h,stats)
    del h
    if pca is None:
        # Use one vote per structure in the covariance. Features remain train-only.
        take=~df.key.duplicated().to_numpy()
        covar=np.zeros((z.shape[1],z.shape[1]),'f')
        for k in range(0,len(z),1024):
            t=z[k:k+1024][take[k:k+1024]]
            covar+=t.T@t
        ev,uc=np.linalg.eigh(covar/take.sum())
        n=160
        pc=uc[:,-n:][:,::-1].T.copy()
        strength=np.maximum(1.,ev[-n:][::-1])**.30
        frac=ev[-n:].sum()/ev.sum()
        pca={'pc':pc,'strength':strength,'fraction':frac}
    hpc=graph_scores(z,pca)
    return d,b,hpc,p,pca
def setup():
    df=lane('fit')
    df=df[df.rel=='='].reset_index(drop=True)
    dev=lane('dev')
    stats=dict(np.load(WORK/'norm.npz'))
    pf=WORK/'pca.npz'
    d,b,h,p,pca=encode_views(df,stats,dict(np.load(pf)) if pf.exists() else None)
    if not pf.exists():np.savez(pf,**pca)
    print('PC fraction',float(pca['fraction']),flush=True)
    # Quantize reference PCs once, prior to both training and inference.
    h=h.astype(np.float16).astype('f')
    dx,bb,hh,pp,_=encode_views(dev,stats,pca)
    train=(d,b,h,p)
    val=(dx,bb,hh,pp)
    fn=WORK/'bank.npz'
    if not fn.exists():
        np.savez_compressed(fn,x=d,b=np.packbits(b,axis=1),h=h.astype(np.float16),task=target(df).astype('uint8'))
    return df,train,dev,val

def learned_covariance(q,x,h,b,sim):
    # Same positive mixture as molsol.endpoint_kernel.matrix, in GPU chunks.
    out=.54*sim+.65
    for a,t,c,r in [(x[q],x,.45,.12),(h[q],h,.63,.12),(x[q][:,P_IDX],x[:,P_IDX],.44,.18)]:
        prod=a@t.T
        dist=(a*a).sum(1)[:,None]+(t*t).sum(1)[None,:]-2*prod
        out+=r*prod/a.shape[1]+c/(1+.70*dist.clamp_min_(0)/a.shape[1])
    return out
def solve(df,train,dev,val):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.73)
        torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(5)
    d,b,h,p=train
    dx,bb,hh,pp=val
    n=len(d)
    ty=target(df)
    x,t,bbt,task=[torch.as_tensor(a,device=device) for a in (d,h,b.astype('f'),ty)]
    y=torch.as_tensor((df.y.to_numpy()-p[np.arange(n),ty]).astype('f'),device=device)
    quality=torch.as_tensor(df.weight.values.astype('f'),device=device)
    start=time.time()
    counts=bbt.sum(1)
    for cross,pair,ridge in ((.50,.82,.34),(.72,.93,.17),(.30,.72,.68),(.55,.89,.11),(.63,.97,.40)):
        name='krr-%02d-%02d-%02d'%(round(cross*100),round(pair*100),round(ridge*100))
        if (WORK/f'{name}.json').exists():continue
        coupling=torch.as_tensor(cov(cross,pair),device=device)
        gram=torch.empty((n,n),device=device,dtype=torch.float32)
        for i in range(0,n,384):
            q=slice(i,i+384)
            u=bbt[q]@bbt.T
            sim=u/(counts[q,None]+counts[None,:]-u).clamp_min_(1.)
            block=learned_covariance(q,x,t,bbt,sim)
            gram[q]=block*coupling[task[q,None],task[None,:]]
        gram.diagonal().add_(ridge/quality)
        print(name,'Gram',round(time.time()-start,2),device,flush=True)
        fac,info=torch.linalg.cholesky_ex(gram)
        if info.item()!=0:raise ArithmeticError('Invalid Gram '+str(info))
        coef=torch.cholesky_solve(y[:,None],fac)[:,0]
        residual=float((gram@coef-y).abs().max())
        # Correct small floating point errors in the solved residual.
        coef+=torch.cholesky_solve((y-gram@coef)[:,None],fac)[:,0]
        assert residual<.01
        dual=(coef[:,None]*coupling[task]).cpu().numpy().astype('d')
        del gram,fac,coef
        if device=='cuda':torch.cuda.empty_cache()
        np.save(WORK/f'{name}.npy',dual)
        print('Solved',name,'max residual',residual,flush=True)
        del dual
    del x,t,bbt,task
    if device=='cuda':torch.cuda.empty_cache()
    # Evaluate the exact serialized inference math, rather than the training path.
    files=sorted(WORK.glob('krr-*.npy'))
    co=np.hstack([np.load(f) for f in files])
    refs=packed_vectors(np.packbits(b,axis=1))
    result=[]
    for i in range(0,len(dev),128):
        q=slice(i,i+128)
        k=matrix(dx[q],hh[q],similarity(bb[q],refs),d,h)
        result.append(k@co)
    for f,a in zip(files,np.hsplit(np.vstack(result),len(files))):
        pred=pp+a
        scores=devstat(dev,pred)
        print(f.stem,[round(m['mae'],4) for m in scores.values()])
        np.savez(WORK/(f.stem+'-dev.npz'),mu=pred)
        dump(f.with_suffix('.json'),dict(dev=scores,device=device,n=len(df)))
    print('kernel seconds',time.time()-start)

def boosted_fit(df,train,dev,val):
    from catboost import CatBoostRegressor
    x,b,h,p=train
    dx,bb,hh,pp=val
    selected=np.argsort(-b.mean(0),kind='stable')[:256]
    np.save(WORK/'selected.npy',selected)
    ti,di=target(df),target(dev)
    mat=features_for_trees(x,b,h,selected)
    valid=features_for_trees(dx,bb,hh,selected)
    w=df.weight.to_numpy()*np.array([1.15,1.,1.,1.7,1.35])[ti]
    for name,depth,rate,seed in [('tree6',6,.052,492),('tree7',7,.043,197)]:
        if (WORK/(name+'.json')).exists():continue
        model=CatBoostRegressor(loss_function='RMSE',iterations=2350,learning_rate=rate,depth=depth,
            random_seed=seed,thread_count=6,allow_writing_files=False,l2_leaf_reg=4,
            border_count=96,rsm=.42,verbose=350,od_type='Iter',od_wait=250,use_best_model=True)
        model.fit(columns(mat,ti),df.y.values-p[np.arange(len(df)),ti],sample_weight=w,
                  eval_set=(columns(valid,di),dev.y.values-pp[np.arange(len(dev)),di]))
        model.save_model(str(WORK/(name+'.cbm')))
        z=boosted(model,valid,pp)
        scores=devstat(dev,z)
        print(name,model.tree_count_,[round(v['mae'],4) for v in scores.values()])
        np.savez(WORK/(name+'-dev.npz'),mu=z)
        dump(WORK/(name+'.json'),dict(dev=scores,trees=model.tree_count_))
if __name__=='__main__':
    guard_fit()
    with threadpool_limits(limits=5):
        {'solve':solve,'trees':boosted_fit}[sys.argv[1]](*setup())
