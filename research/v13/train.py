"""Shared graph readouts with a structure trend, robust residuals and one-sided loss."""
from data import *
from molsol.endpoint_nets import Head,transform,P_IDX,TASKS
from molsol.kernel import scale
import torch,sys,time,copy,gc
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
CONFIGS={
 'exact':dict(bounds=0.,aux=0.,tail=.0,fp=False,drop=.18),
 'limits':dict(bounds=.65,aux=.0,tail=.0,fp=False,drop=.18),
 'balance':dict(bounds=.42,aux=.14,tail=.55,fp=True,drop=.22),
 'polar':dict(bounds=.25,aux=.28,tail=.20,fp=False,drop=.26),
 'finger':dict(bounds=.12,aux=0.,tail=.15,fp=True,drop=.20)}
def scaling(df,x,h):
    mask=df.rel.values=='='
    # Train-only scaling, in blocks to bound RAM usage.
    dm,ds=scale(x[mask])
    stats=[scale(h[mask,k:k+96]) for k in range(0,h.shape[1],96)]
    hm,hs=[np.concatenate(t) for t in zip(*stats)]
    mat=np.column_stack([np.ones(len(df)),np.clip((x[:,P_IDX]-dm[P_IDX])/ds[P_IDX],-5,5)])
    beta=[]
    for task in TASKS:
        ii=mask & (df.task.values==task)
        m=mat[ii]
        w=df.weight.values[ii,None]
        y=df.y.values[ii]
        b=np.linalg.solve(m.T@(m*w)+np.diag([.05]+[35]*len(P_IDX)),(m*w).T@y)
        for _ in range(4):
            rw=w/np.maximum(1.,np.abs(m@b-y)[:,None])
            b=np.linalg.solve(m.T@(m*rw)+np.diag([.05]+[35]*len(P_IDX)),(m*rw).T@y)
        beta.append(b)
    return dict(dm=dm,ds=ds,hm=hm,hs=hs,beta=np.stack(beta,1).astype('f'))
def auxiliary(df):
    # Two supervised targets available only for paired *training* structures.
    # Never use melting points, logP measurements or GSE as inputs.
    idx=df[(df.task=='intrinsic')&(df.source=='SolCbio3')]
    assert (idx.split=='fit').all()
    lookup={v:i for i,ids in zip(idx.index,idx.ref) for v in str(ids).split('|')}
    arr=np.full((len(df),2),np.nan,dtype='f')
    built={}
    for r in __import__('scan').read(BASE/'raw/SolCbio3Database_v1.csv'):
        if r['id'] not in lookup:continue
        try:a,b=float(r['mp']),float(r['logPN'])
        except ValueError:continue
        if not (-200<a<550 and -8<b<15):continue
        built.setdefault(lookup[r['id']],[]).append([(a-110)/100,(b-2)/2.0])
    for i,v in built.items():arr[i]=np.median(v,axis=0)
    print('Auxiliary fit pairs',len(built))
    return arr

def pairs(x,dev):return tuple(torch.as_tensor(np.asarray(v),device=dev) for v in x)
def fit_model(name,seed,a,b,labels,z,valid,device,epochs=105):
    t=time.time()
    study=CONFIGS[name]
    cfg=dict(width=256,use_fp=study['fp'],drop=study['drop'])
    tag=f'{name}-{seed}'
    if (WORK/(tag+'.json')).exists():return
    torch.manual_seed(seed)
    model=Head(**cfg).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00010)
    y,task,sign,weight,extra=labels
    is_eq=sign==0
    task_scale=torch.tensor([1.1,1.,.90,2.15,1.38],device=device)
    w=task_scale[task]*weight*(1+study['tail']*torch.sigmoid((-5.-y)*2)*is_eq)
    # The target relation is y <= L (sign +1) or y >= L (sign -1).
    eligible=torch.where(is_eq | (study['bounds']>0))[0]
    best=1e6
    best_epoch=0
    best_state=None
    hist=[]
    print('Fitting',tag,len(eligible),'rows',device,flush=True)
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        ids=eligible[torch.randperm(len(eligible),device=device)]
        for ii in ids.split(320):
            if len(ii)<3:continue
            opt.zero_grad(set_to_none=True)
            m,s,l,aux=model(*(x[ii] for x in a))
            k=task[ii,None]
            err=m.gather(1,k).squeeze(-1)-y[ii]
            sig=s.gather(1,k).squeeze(-1)
            exact=is_eq[ii]
            penalty=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.65,reduction='none')
            violation=F.relu(sign[ii]*err)
            bound=F.smooth_l1_loss(violation,torch.zeros_like(violation),beta=.6,reduction='none')
            dist=err.detach().abs()/sig+sig.log()
            core=torch.where(exact,penalty+.12*dist,study['bounds']*bound)
            loss=(core*w[ii]).mean()
            domain=(task[ii]!=0)&(task[ii]!=3)
            loss+=.08*F.binary_cross_entropy_with_logits(l,domain.float())
            avail=torch.isfinite(extra[ii][:,0])
            auxerr=F.smooth_l1_loss(aux,extra[ii].nan_to_num(),beta=.5,reduction='none').mean(1)
            loss+=study['aux']*(auxerr*avail).sum()/avail.sum().clamp_min(5.)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(loss.detach())
        sched.step()
        model.eval()
        with torch.inference_mode():
            mu,sd,dom,_=model(*b)
            p=mu.cpu().numpy()
        met=devstat(valid,p)
        score=sum(k*met[t]['score'] for k,t in zip([.26,.13,.16,.27,.18],TAGS))
        hist.append(dict(epoch=epoch,loss=torch.stack(losses).mean().item(),score=score,dev=met))
        if score<best:
            best=score
            best_epoch=epoch
            best_state=copy.deepcopy(model.state_dict())
        if epoch%15==0:
            print(tag,'epoch',epoch,'best',best_epoch,round(best,4),[round(m['mae'],3) for m in met.values()],round(time.time()-t,1),flush=True)
        if epoch>=52 and epoch-best_epoch>=22:break
    model.load_state_dict(best_state)
    torch.save(model.cpu().state_dict(),WORK/(tag+'.pt'))
    with torch.inference_mode():
        mu,sd,dom,_=model.to(device).eval()(*b)
        np.savez(WORK/(tag+'-dev.npz'),mu=mu.cpu().numpy(),sd=sd.cpu().numpy(),domain=dom.cpu().numpy())
    dump(WORK/(tag+'.json'),dict(config=cfg,study=study,seed=seed,epochs=epochs,history=hist,best=hist[best_epoch-1],
                  runtime=time.time()-t,n_train=len(eligible),nparams=sum(v.numel() for v in model.parameters())))
    print('Best',tag,best_epoch,round(best,4),[round(m['mae'],4) for m in hist[best_epoch-1]['dev'].values()],flush=True)

def main(names):
    guard_fit()
    assert TAGS==TASKS
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.40)
    train=lane('fit')
    dev=lane('dev')
    x,b,h=arrays(train)
    stats=scaling(train,x,h)
    f=WORK/'norm.npz'
    if f.exists():
        for k,v in stats.items():np.testing.assert_allclose(np.load(f)[k],v,atol=1e-6,rtol=1e-5)
    else:np.savez(f,**stats)
    a=pairs(transform(x,b,h,stats),device)
    del x,b,h
    gc.collect()
    d=pairs(transform(*arrays(dev),stats),device)
    aux=auxiliary(train)
    labels=pairs((train.y.values.astype('f'),target(train),train.rel.map({'=':0.,'<':1.,'>':-1.}).values.astype('f'),train.weight.values.astype('f'),aux),device)
    for name in names:
        variant,seed=name.split('-')
        fit_model(variant,int(seed),a,d,labels,stats,dev,device)
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    with threadpool_limits(limits=4):main(sys.argv[1:])
