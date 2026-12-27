"""Warm-started, censor-aware multi-task graph readouts with within-assay pair ranking."""
from base14 import *
from molsol.endpoint_nets import Head,transform
from molsol.chemistry import NAMES
import torch,time,copy,gc
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata

RUNS={
  'cold':(None,1.5e-3,0.,.0,0.),
  'transfer':('exact-471',5.e-4,0.,0.,.0),
  'rank':('exact-471',3.5e-4,.26,.16,.04),
  'margin':('limits-471',2.8e-4,.38,.28,.09),
  'finger':('balance-137',4.5e-4,.20,.20,.08),
  'low':('polar-923',3.5e-4,.16,.28,.10),
  'diverse':('finger-471',3.4e-4,.28,.26,.06),
  'cold_rank':(None,1.5e-3,.26,.16,.04)}
class Extension(nn.Module):
    def __init__(self,tag):
        super().__init__()
        cfg=dict(width=256,use_fp=False,drop=.2) if not tag else load(V13/'model.json')['networks'][tag]
        self.cfg=cfg
        self.parent=Head(**cfg)
        if tag:
            self.parent.load_state_dict(torch.load(V13/(tag+'.pt'),map_location='cpu',weights_only=True),strict=True)
        self.readout=nn.Linear(128,4)
        with torch.no_grad():self.readout.bias.copy_(torch.tensor([.90,1.7,.4,.4]))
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
        return base,q,logits
def auc(y,s):
    positive=y==1
    good=y>=0
    p=int(positive.sum());n=int(good.sum()-p)
    if p*n==0:return None
    return float((rankdata(s[good])[positive[good]].sum()-p*(p+1)/2)/(p*n))
def cuda_args(arr,dev):return tuple(torch.as_tensor(np.ascontiguousarray(v),device=dev) for v in arr)
def block_arrays(rows,stats,device,old=False):
    dest=[torch.empty((len(rows),size),dtype=torch.float32,device=device) for size in (121,2048,512,5)]
    for j in range(0,len(rows),768):
        entries=rows[j:j+768]
        data=prev_matrix(entries) if old else axy([r['idx'] for r in entries])
        args=transform(*data,stats)
        for out,mat in zip(dest,args):out[j:j+len(entries)].copy_(torch.from_numpy(mat))
    mw=torch.tensor([math.log(float(r['mw'])/300.) for r in rows],device=device,dtype=torch.float32)
    return (*dest,mw)
def olddata(rows,device):
    task=np.array([TASKS.index(r['task']) for r in rows])
    y=np.array([r['y'] for r in rows],'f')
    rel=np.array([{'=':0,'>':1,'<':-1}[r['rel']] for r in rows],'f')
    w=np.array([float(r['weight']) for r in rows],'f')*np.array([1.28,1.0,.94,1.5,1.15],'f')[task]
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):
        # Only exact pairs. Prefer same-assay comparisons among literature series.
        k=r['assays'] if r['assays'] else r['source']
        if rel[i]==0:groups[r['task'],k].append(i)
    rng=np.random.default_rng(14)
    pairs=np.tile(np.arange(len(rows))[:,None],(1,8))
    for g in groups.values():
        if len(g)<2:continue
        for j in range(8):pairs[g,j]=rng.permutation(g)
    return cuda_args([task,y,rel,w,pairs],device)
def oldscore(rows,p):
    target=np.array([r['y'] for r in rows])
    out={}
    for j,t in enumerate(TASKS):
        idx=np.array([r['task']==t for r in rows])
        y=target[idx];pred=p[idx,j];e=pred-y
        rho=np.corrcoef(rankdata(y),rankdata(pred))[0,1]
        mae=abs(e).mean()
        tail=abs(e[y<=-5]).mean()
        out[t]=dict(mae=float(mae),rho=float(rho),low_mae=float(tail),score=float(.86*mae+.14*tail+.20*(1-rho)))
    return out
def predictions(model,arr):
    out=[]
    with torch.inference_mode():
        for i in range(0,len(arr[0]),512):
            out.append([t.cpu().numpy() for t in model(*(z[i:i+512] for z in arr))])
    return [np.concatenate(v) for v in zip(*out)]
def row_score(train_info,dev_pair):
    base,q,logits=dev_pair
    (y,valid,labels,_),oldrows=train_info
    a=[auc(labels[:,i],logits[:,i]) for i in range(3)]
    p=1/(1+np.exp(-np.clip(logits,-30,30)))
    brier=((p-labels)**2)[labels>=0].mean()
    mae=abs(q-y)[valid].mean()
    legacy=oldscore(oldrows,base)
    legacy_score=np.mean([d['score'] for d in legacy.values()])
    criterion=(1-a[1])+.35*(1-np.mean(a))+.65*brier+.38*mae+.45*legacy_score
    return dict(auc=a,brier=float(brier),clipped_mae=float(mae),prior=legacy,loss=float(criterion))
def rank_loss(pred,y):
    delta=y-y.roll(1);d=pred-pred.roll(1)
    valid=delta.abs()>.14
    return (F.softplus(-delta.sign()*d*3.)*valid).sum()/valid.sum().clamp_min(1)
def save_head(model,tag):
    # State dictionary with CPU arrays only. Deployment is independent of optimizer code.
    state={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()
           if not any(k.startswith('parent.'+s+'.') for s in ['scale','domain','aux'])}
    np.savez(TRIAL/(tag+'.npz'),**state)
def train(kind,seed,device,banks,sets,epochs):
    tag=f'{kind}-{seed}'
    if (TRIAL/(tag+'.json')).exists():return
    start=time.time()
    warm,lr,pair,opair,tail=RUNS[kind]
    torch.manual_seed(seed)
    net=Extension(warm).to(device)
    a,o,valid,ov=banks
    (sq,agree,sy,smw),(ot,oy,osign,ow,neighbors),info=sets
    net.eval()
    if warm:
        with torch.inference_mode():
            q0=net(*(m[:128] for m in ov))[0]
            prior=net.parent(*(m[:128] for m in ov[:4]))[0]
            delta=(q0-prior).abs().max().item()
        assert delta<1e-6
    else:delta=None
    original=[m.detach().clone() for m in net.parent.parameters()]
    opt=torch.optim.AdamW([dict(params=net.parent.parameters(),lr=lr),dict(params=net.readout.parameters(),lr=.0022)],
                          weight_decay=.025)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=4.e-5)
    best=1.e6;beststate=None;epochkeep=0;history=[]
    print('Fit',tag,'from',warm,'device',device,flush=True)
    for epoch in range(1,epochs+1):
        net.train()
        order=torch.randperm(len(sq),device=device)
        roll=torch.randperm(len(oy),device=device)
        batches=order.split(352)
        replay=torch.tensor_split(roll,len(batches))
        losses=[]
        for ix,jx in zip(batches,replay):
            if not len(ix):continue
            cand=neighbors[jx,epoch%8]
            jo=torch.cat([jx,cand]) if opair else jx
            vals=[torch.cat([t[ix],r[jo]]) for t,r in zip(a,o)]
            opt.zero_grad(set_to_none=True)
            yprev,score,logits=net(*vals)
            sc=score[:len(ix)]
            y=sy[ix];valids=y>=0
            ce=F.binary_cross_entropy_with_logits(logits[:len(ix)],y.clamp_min(0),reduction='none')
            ce=(ce*valids*torch.tensor([.7,1.6,.7],device=device)).sum()/valids.sum()
            err=F.smooth_l1_loss(sc,sq[ix],reduction='none',beta=.25)
            qloss=(err*agree[ix]).sum()/agree[ix].sum().clamp_min(1)
            loss=ce+.75*qloss
            if pair:loss+=pair*rank_loss(sc,sq[ix])
            prev=yprev[len(ix):].gather(1,ot[jo,None]).flatten()
            pred=prev[:len(jx)]
            e=pred-oy[jx]
            e=torch.where(osign[jx]==0,e,torch.relu(-osign[jx]*e))
            ww=ow[jx]*(1.+tail*torch.sigmoid(2*(-5.-oy[jx])))
            eloss=(F.smooth_l1_loss(e,torch.zeros_like(e),beta=.65,reduction='none')*ww).mean()
            loss+=.96*eloss
            if opair:
                dv=oy[jx]-oy[cand];mask=dv.abs()>.22
                rank=F.softplus(-dv.sign()*(pred-prev[len(jx):])*2.0)
                loss+=opair*(rank*mask).sum()/mask.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        net.eval()
        _,dvq,l=predictions(net,valid)
        legacy,_,_=predictions(net,ov)
        stats=row_score(info,(legacy,dvq,l))
        value=stats['loss']
        history.append(dict(epoch=epoch,train=torch.stack(losses).mean().item(),**stats))
        if value<best:
            best=value;epochkeep=epoch;beststate=copy.deepcopy(net.state_dict())
        if epoch%8==0:
            print(tag,epoch,'best',epochkeep,round(best,5),'dev AUC',round(stats['auc'][1],4),'Q',round(stats['clipped_mae'],3),'s',round(time.time()-start,1),flush=True)
        if epoch>=25 and epoch-epochkeep>=12:break
    assert beststate is not None
    net.load_state_dict(beststate)
    net.eval()
    diff=sum(float((x-y).square().sum()) for x,y in zip(net.parent.parameters(),original))**.5
    save_head(net,tag)
    old,_,_=predictions(net,ov)
    _,dvq,cls=predictions(net,valid)
    np.savez(TRIAL/(tag+'-dev.npz'),base=old,q=dvq,logits=cls)
    report=dict(tag=tag,seed=seed,epochs=epochs,parent=warm,architecture=net.cfg,zero_step_max=delta,change_l2=diff,
                originals=0 if not warm else sum(p.numel() for p in net.parent.parameters()),best=history[epochkeep-1],
                history=history,seconds=time.time()-start)
    save(TRIAL/(tag+'.json'),report)
    print('Selected',tag,epochkeep,'score',round(best,5),'AUC',round(report['best']['auc'][1],4),flush=True)
def main(args):
    guard()
    if not torch.cuda.is_available():device='cpu'
    else:
        device='cuda';torch.cuda.set_per_process_memory_fraction(.23)
    torch.set_num_threads(3)
    st=dict(np.load(V13/'norm.npz'))
    fit=assay_rows('fit');dev=assay_rows('dev')
    q,ok,t,m=assay_labels(fit)
    assert ok.all()
    print('Building batches',device,flush=True)
    a=block_arrays(fit,st,device)
    v=block_arrays(dev,st,device)
    old=history('fit');od=history('dev')
    o=block_arrays(old,st,device,True)
    ov=block_arrays(od,st,device,True)
    sets=(cuda_args((q,ok,t,m),device),olddata(old,device),(assay_labels(dev),od))
    print('In memory',len(q),len(old),'GPU MiB',torch.cuda.memory_allocated()//2**20 if device=='cuda' else 0,flush=True)
    for case in args:
        name,seed,n=case.split(':')
        train(name,int(seed),device,(a,o,v,ov),sets,int(n))
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    with threadpool_limits(limits=3):main(sys.argv[1:])
