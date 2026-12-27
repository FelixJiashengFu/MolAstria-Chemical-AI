"""Learn the clipped response distribution from determinate observations."""
from learn14 import *
from molsol.screen_math import GRID,quantile
class Distribution(Extension):
    def __init__(self,tag):
        warm=load(TRIAL/(tag+'.json'))['parent']
        super().__init__(warm)
        old=dict(np.load(TRIAL/(tag+'.npz'),allow_pickle=False))
        missing,extra=self.load_state_dict({k:torch.from_numpy(v) for k,v in old.items()},strict=False)
        assert not extra and all(k.split('.')[1] in ('scale','domain','aux') for k in missing)
        self.mass=nn.Linear(128,len(GRID))
        with torch.no_grad():
            self.mass.bias.fill_(-.5);self.mass.bias[0]=1.55;self.mass.bias[-1]=2.65
    def forward(self,x,h,b,prior,logmass):
        m=self.parent
        views=[m.desc(x),m.graph(h)]
        if m.use_fp:views.append(m.fp(b))
        z=m.trunk(torch.cat(views,1))
        base=prior+m.residual(z)
        t=self.readout(z)
        center=t[:,0]+1.35*logmass
        logits=torch.stack([center+F.softplus(t[:,1]),center,center-F.softplus(t[:,2])],1)
        q=.47712125472+1.66900678*torch.sigmoid(t[:,3])
        return base,q,logits,self.mass(z)
def prob(u):
    v=np.exp(u-u.max(1,keepdims=True))
    return v/v.sum(1,keepdims=True)
def assess(net,valid,ov,info):
    _,q,l,u=predictions(net,valid)
    base=predictions(net,ov)[0]
    stats=row_score(info,(base,q,l))
    (target,valid,_,_),_=info
    mass=prob(u)
    point=quantile(mass,.5)
    lo=quantile(mass,.05);hi=quantile(mass,.95)
    err=abs(point-target)
    iscore=hi-lo+20*np.maximum(lo-target,0)+20*np.maximum(target-hi,0)
    crps=((np.cumsum(mass,1)-(target[:,None]<=GRID))**2).mean()
    score=stats['loss']+.65*err.mean()+.088*iscore.mean()+.9*crps
    stats.update(score=float(score),crps=float(crps),interval_score=float(iscore.mean()),mae50=float(err.mean()),
                 coverage=float(((target>=lo-1.e-6)&(target<=hi+1.e-6)).mean()))
    return stats,dict(q=q,logits=l,base=base,mass=mass)
def fit(tag,variant,banks,sets,device):
    name=f'law{variant}-'+tag
    if (TRIAL/(name+'.json')).exists():return
    a,o,valid,ov=banks
    (sq,agree,sy,smw),(ot,oy,osign,ow,neighbors),info=sets
    ser=(sq-GRID[0])/(GRID[1]-GRID[0])
    step=torch.arange(len(GRID),device=device)[None,:]
    dist=F.relu(1.-(ser[:,None]-step).abs())
    dist=dist/dist.sum(1,keepdim=True)
    cd=torch.cumsum(dist,1)
    torch.manual_seed(int(tag.split('-')[1])+variant*373)
    net=Distribution(tag).to(device)
    initial=[p.detach().clone() for p in net.parent.parameters()]
    lr={1:1.7e-4,2:3.4e-4,3:9.e-5}[variant]
    epochs={1:36,2:33,3:30}[variant]
    opt=torch.optim.AdamW([dict(params=net.parent.parameters(),lr=lr),
                           dict(params=net.readout.parameters(),lr=lr*1.4),
                           dict(params=net.mass.parameters(),lr=.004)],weight_decay=.025)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=3.e-5)
    start=time.time()
    best=1.e9;keep=0;progress=[]
    weights=torch.tensor([.65,1.65,.7],device=device)
    print('Fit distribution',name,flush=True)
    for epoch in range(1,epochs+1):
        net.train()
        split=torch.randperm(len(sq),device=device).split(368)
        replay=torch.tensor_split(torch.randperm(len(oy),device=device),len(split))
        losses=[]
        for ix,jx in zip(split,replay):
            opt.zero_grad(set_to_none=True)
            vals=[torch.cat((t[ix],r[jx])) for t,r in zip(a,o)]
            prev,q,l,u=net(*vals)
            n=len(ix);d=u[:n];t=sy[ix];sc=q[:n]
            prob=F.softmax(d,1)
            rps=torch.sum((torch.cumsum(prob,1)-cd[ix]).square(),1).mean()/len(GRID)
            ent=-(F.log_softmax(d,1)*dist[ix]).sum(1).mean()
            ce=F.binary_cross_entropy_with_logits(l[:n],t.clamp_min(0),reduction='none')
            loss=(ce*weights*(t>=0)).sum()/(t>=0).sum()
            err=F.smooth_l1_loss(sc,sq[ix],beta=.17)
            e=prev[n:].gather(1,ot[jx,None]).flatten()-oy[jx]
            e=torch.where(osign[jx]==0,e,torch.relu(-osign[jx]*e))
            old=(F.smooth_l1_loss(e,torch.zeros_like(e),reduction='none',beta=.60)*ow[jx]).mean()
            loss+=.6*err+(.19 if variant!=2 else .05)*rank_loss(sc,sq[ix])+old
            loss+=(2.25 if variant==3 else 3.5)*rps+(.38 if variant!=1 else .18)*ent
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step();losses.append(loss.detach())
        anneal.step()
        net.eval()
        stats,dev=assess(net,valid,ov,info)
        progress.append(dict(epoch=epoch,train=torch.stack(losses).mean().item(),**stats))
        if stats['score']<best:
            best=stats['score'];keep=epoch
            selected=copy.deepcopy(net.state_dict())
        if epoch%8==0:print(name,epoch,keep,'med',round(stats['mae50'],4),'IS',round(stats['interval_score'],4),'secs',round(time.time()-start,2),flush=True)
        if epoch>=21 and epoch-keep>=12:break
    net.load_state_dict(selected)
    net.eval()
    report,dev=assess(net,valid,ov,info)
    save_head(net,name)
    np.savez(TRIAL/(name+'-dev.npz'),**dev)
    diff=sum(float((x.detach()-y).square().sum()) for x,y in zip(net.parent.parameters(),initial))**.5
    save(TRIAL/(name+'.json'),dict(tag=name,parent=tag,source_hash=sha(TRIAL/(tag+'.npz')),change_l2=diff,
         architecture=net.cfg,epochs=epochs,history=progress,best=progress[keep-1],seconds=time.time()-start))
    print('Selected',name,keep,'AUC10',report['auc'][1],'med',report['mae50'],'IS',report['interval_score'],flush=True)
def main(args):
    guard()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.23)
    torch.set_num_threads(2)
    st=dict(np.load(V13/'norm.npz'))
    fitrows=assay_rows('fit');devrows=assay_rows('dev')
    labels=assay_labels(fitrows)
    assert labels[1].all()
    a=block_arrays(fitrows,st,device);v=block_arrays(devrows,st,device)
    old=history('fit');od=history('dev')
    o=block_arrays(old,st,device,True);ov=block_arrays(od,st,device,True)
    sets=cuda_args(labels,device),olddata(old,device),(assay_labels(devrows),od)
    for case in args:
        spec,variant=case.split(':')
        fit(spec,int(variant),(a,o,v,ov),sets,device)
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    with threadpool_limits(limits=2):main(sys.argv[1:])
