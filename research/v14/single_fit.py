"""AID-only transfer controls. No old measured target enters their training, validation or selection."""
from learn14 import *
from molsol.screen_math import GRID,quantile
from distribution_fit import Distribution,prob
class Single(Distribution):
    def __init__(self,fp,width):
        nn.Module.__init__(self)
        self.cfg=dict(width=width,use_fp=fp,drop=.28 if fp else .32)
        self.parent=Head(**self.cfg)
        self.mass=nn.Linear(128,len(GRID))
        self.readout=nn.Linear(128,4)
        with torch.no_grad():
            self.mass.bias.fill_(-.35);self.mass.bias[0]=1.85;self.mass.bias[-1]=2.65
            self.readout.bias.copy_(torch.tensor([.90,1.7,.4,.4]))
            self.parent.residual.weight.zero_();self.parent.residual.bias.zero_()
def fit(banks,seed,width,fp,epochs,device):
    tag=f'only{width}fp{int(fp)}-{seed}'
    if (TRIAL/(tag+'.json')).exists():return
    torch.manual_seed(seed)
    net=Single(fp,width).to(device)
    a,v,labels,info=banks
    sq,agree,sy,smw=labels
    ser=(sq-GRID[0])/(GRID[1]-GRID[0])
    bins=torch.arange(len(GRID),device=device)[None,:]
    dist=F.relu(1.-(ser[:,None]-bins).abs());dist/=dist.sum(1,keepdim=True)
    cd=torch.cumsum(dist,1)
    opt=torch.optim.AdamW([dict(params=net.parent.parameters(),lr=.00175),
                          dict(params=net.readout.parameters(),lr=.0024),
                          dict(params=net.mass.parameters(),lr=.0033)],weight_decay=.04)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=3.e-5)
    weight=torch.tensor([.65,1.65,.70],device=device)
    q,valid,y,_=info
    best=1.e6;keep=0;progress=[];start=time.time()
    print('AID-only',tag,device,flush=True)
    for epoch in range(1,epochs+1):
        net.train()
        losses=[]
        for ix in torch.randperm(len(sq),device=device).split(320):
            if len(ix)<3:continue
            opt.zero_grad(set_to_none=True)
            _,s,l,u=net(*(x[ix] for x in a))
            rps=(torch.cumsum(F.softmax(u,1),1)-cd[ix]).square().mean()
            ent=-(F.log_softmax(u,1)*dist[ix]).sum(1).mean()
            t=sy[ix]
            ce=F.binary_cross_entropy_with_logits(l,t.clamp_min(0),reduction='none')
            loss=(ce*weight*(t>=0)).sum()/(t>=0).sum()
            loss+=.7*F.smooth_l1_loss(s,sq[ix],beta=.18)+(.24 if fp else .1)*rank_loss(s,sq[ix])+3.*rps+.23*ent
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step();losses.append(loss.detach())
        decay.step()
        net.eval()
        _,response,logits,u=predictions(net,v)
        masses=prob(u)
        p=1/(1+np.exp(-logits.clip(-30,30)))
        scores=[auc(t,s) for t,s in zip(y.T,logits.T)]
        err=abs(quantile(masses,.5)-q)[valid].mean()
        brier=((p-y)**2)[y>=0].mean()
        crps=((np.cumsum(masses,1)-(q[:,None]<=GRID))**2).mean()
        value=float(1-scores[1]+.40*(1-np.mean(scores))+.6*brier+.33*err+.43*crps)
        progress.append(dict(epoch=epoch,train=torch.stack(losses).mean().item(),loss=value,auc=scores,
                         mae50=float(err),brier=float(brier),crps=float(crps)))
        if value<best:
            best=value;keep=epoch
            selected=copy.deepcopy(net.state_dict())
        if epoch>=25 and epoch-keep>=12:break
    net.load_state_dict(selected);net.eval()
    save_head(net,tag)
    _,response,logits,u=predictions(net,v)
    np.savez(TRIAL/(tag+'-dev.npz'),q=response,logits=logits,mass=prob(u))
    save(TRIAL/(tag+'.json'),dict(tag=tag,architecture=net.cfg,epochs=epochs,parent=None,
             history=progress,best=progress[keep-1],seconds=time.time()-start))
    print('best',tag,keep,progress[keep-1],round(time.time()-start,2),flush=True)
def main(args):
    guard()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.21)
    torch.set_num_threads(2)
    st=dict(np.load(V13/'norm.npz'))
    rows=assay_rows('fit');dev=assay_rows('dev')
    labels=assay_labels(rows);assert labels[1].all()
    a=block_arrays(rows,st,device);v=block_arrays(dev,st,device)
    banks=(a,v,cuda_args(labels,device),assay_labels(dev))
    for z in args:
        s,w,fp,n=map(int,z.split(':'))
        fit(banks,s,w,bool(fp),n,device)
if __name__=='__main__':
    with threadpool_limits(limits=2):main(sys.argv[1:])
