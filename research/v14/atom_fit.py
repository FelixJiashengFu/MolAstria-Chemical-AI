"""Trainable bond-gated atom messages alongside the frozen foundation representation."""
from learn14 import *
from graph_data import G,BLOCK
from distribution_fit import Distribution,assess
from molsol.screen_math import GRID
import time
def seq(layer,width,p=.0):
    return nn.Sequential(layer,nn.BatchNorm1d(width),nn.SiLU(),nn.Dropout(p))
class Atomic(nn.Module):
    def __init__(self,width,depth):
        super().__init__()
        self.start=seq(nn.Linear(72,width),width)
        self.bond=nn.Linear(14,width)
        self.gate=nn.Linear(14,width)
        self.msg=nn.ModuleList(nn.Linear(width,width,bias=False) for _ in range(depth))
        self.step=nn.ModuleList(seq(nn.Linear(width*2,width,bias=False),width,.085) for _ in range(depth))
        self.fuse=seq(nn.Linear(width*2,128),128,.12)
        self.project=nn.Linear(128,128)
    def forward(self,pack):
        a,e,src,dst,owner,n=pack
        h=self.start(a)
        shift=self.bond(e)
        gate=torch.sigmoid(self.gate(e))*2.
        def pool(h):
            return h.new_zeros(len(n),h.size(1)).index_add_(0,owner,h)/n[:,None]
        early=pool(h)
        for l,step in zip(self.msg,self.step):
            msg=F.silu(l(h).index_select(0,src)+shift)*gate
            total=msg.new_zeros(len(h),msg.size(1)).index_add_(0,dst,msg)
            h=step(torch.cat((h,total),1))+.60*h
        r=self.fuse(torch.cat((early,pool(h)),1))
        return self.project(r)

class Local(Distribution):
    def __init__(self,tag,width,depth):
        parent=load(TRIAL/(tag+'.json'))['parent']
        super().__init__(parent)
        old=dict(np.load(TRIAL/(tag+'.npz'),allow_pickle=False))
        missing,extra=self.load_state_dict({k:torch.from_numpy(v) for k,v in old.items()},strict=False)
        assert not extra and all(k.split('.')[1] in ('scale','domain','aux') for k in missing)
        self.atom=Atomic(width,depth)
    def forward(self,g,x,h,b,prior,logmass):
        m=self.parent
        views=[m.desc(x),m.graph(h)]
        if m.use_fp:views.append(m.fp(b))
        z=m.trunk(torch.cat(views,1))
        z=z+self.atom(g)
        base=prior+m.residual(z)
        t=self.readout(z)
        center=t[:,0]+1.35*logmass
        logits=torch.stack([center+F.softplus(t[:,1]),center,center-F.softplus(t[:,2])],1)
        q=.47712125472+1.66900678*torch.sigmoid(t[:,3])
        return base,q,logits,self.mass(z)

class Cache:
    def __init__(self,mode,rows,device):
        meta=load(G/(mode+'.json'))
        assert meta['n']==len(rows)
        self.device=device
        nn=[];ee=[]
        for i,item in enumerate(meta['files']):
            f=G/item['path']
            assert sha(f)==item['sha']
            with np.load(f) as z:
                assert z['keys'].tolist()==[r['key'] for r in rows[BLOCK*i:BLOCK*(i+1)]]
                nn.extend(z['counts']);ee.extend(z['nedge'])
        n=int(sum(nn));m=int(sum(ee))
        print('atom/bond count',n,m,flush=True)
        self.node=torch.empty((n,71),device=device,dtype=torch.uint8)
        self.mass=torch.empty((n,1),device=device)
        self.edge=torch.empty((m,14),device=device,dtype=torch.uint8)
        self.source=torch.empty(m,device=device,dtype=torch.uint8)
        a=b=0
        for item in meta['files']:
            with np.load(G/item['path']) as z:
                v=z['atom'];e=z['bond'];s=z['src']
                self.node[a:a+len(v)].copy_(torch.from_numpy(v[:,:71].astype('uint8')))
                self.mass[a:a+len(v)].copy_(torch.from_numpy(v[:,71:]))
                self.edge[b:b+len(e)].copy_(torch.from_numpy(e))
                self.source[b:b+len(e)].copy_(torch.from_numpy(s))
                a+=len(v);b+=len(e)
        self.nc=torch.tensor(np.array(nn),dtype=torch.long,device=device)
        self.ec=torch.tensor(np.array(ee),dtype=torch.long,device=device)
        self.np=self.nc.cumsum(0)-self.nc
        self.ep=self.ec.cumsum(0)-self.ec
        self.rev=torch.arange(150000,device=device)^1
        self.pos=torch.arange(150000,device=device)
        self.ncounts=np.array(nn);self.ecounts=np.array(ee)
    def batch(self,ids):
        sz=len(ids);nv=int(self.ncounts[ids].sum());ne=int(self.ecounts[ids].sum())
        ix=torch.as_tensor(ids,dtype=torch.long,device=self.device)
        n=self.nc[ix];m=self.ec[ix]
        a=n.cumsum(0)-n;b=m.cumsum(0)-m
        owner=torch.repeat_interleave(self.pos[:sz],n,output_size=nv)
        edge_ids=torch.repeat_interleave(self.pos[:sz],m,output_size=ne)
        idx=self.pos[:nv]+(self.np[ix]-a).index_select(0,owner)
        j=self.pos[:ne]+(self.ep[ix]-b).index_select(0,edge_ids)
        src=self.source.index_select(0,j).long()+a.index_select(0,edge_ids)
        dst=src.index_select(0,self.rev[:ne])
        node=torch.cat((self.node.index_select(0,idx).float(),self.mass.index_select(0,idx)),1)
        edges=self.edge.index_select(0,j).float()
        return node,edges,src,dst,owner,n.float()

@torch.no_grad()
def evaluate(net,banks,sets):
    a,o,g,v,ov,dev=banks
    info=sets[-1]
    out=[]
    for arr,start in [(v,0),(ov,len(v[0]))]:
        parts=[]
        for j in range(0,len(arr[0]),192):
            batch=np.arange(start+j,start+min(len(arr[0]),j+192))
            f=net(dev.batch(batch),*(t[j:j+192] for t in arr))
            parts.append([z.cpu().numpy() for z in f])
        out.append(tuple(np.concatenate(v) for v in zip(*parts)))
    _,q,l,u=out[0]
    base=out[1][0]
    from distribution_fit import prob,quantile
    stats=row_score(info,(base,q,l))
    target=info[0][0];mass=prob(u)
    point=quantile(mass,.5)
    lo=quantile(mass,.05);hi=quantile(mass,.95)
    iscore=hi-lo+20*np.maximum(lo-target,0)+20*np.maximum(target-hi,0)
    crps=((np.cumsum(mass,1)-(target[:,None]<=GRID))**2).mean()
    # Emphasize changes in the legacy heads, still requiring high screening quality.
    legacy=np.mean([x['score'] for x in stats['prior'].values()])
    score=stats['loss']+.25*abs(point-target).mean()+.03*iscore.mean()+.3*crps+.4*legacy
    stats.update(score=float(score),crps=float(crps),interval_score=float(iscore.mean()),mae50=float(abs(point-target).mean()))
    return stats,dict(q=q,logits=l,base=base,mass=mass)
def fit(source,dim,depth,seed,epochs,banks,sets,device):
    tag=f'atom{dim}x{depth}-{seed}'
    if (TRIAL/(tag+'.json')).exists():return
    a,o,g,v,ov,dev=banks
    (sq,agree,sy,smw),(ot,oy,osign,ow,neighbors),info=sets
    ser=(sq-GRID[0])/(GRID[1]-GRID[0])
    bins=torch.arange(len(GRID),device=device)[None,:]
    dist=F.relu(1.-(ser[:,None]-bins).abs());dist/=dist.sum(1,keepdim=True)
    cd=torch.cumsum(dist,1)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Local(source,dim,depth).to(device)
    before=[p.detach().clone() for p in net.atom.parameters()]
    opt=torch.optim.AdamW([dict(params=net.parent.parameters(),lr=9.5e-5),
                          dict(params=net.readout.parameters(),lr=2.0e-4),
                          dict(params=net.mass.parameters(),lr=2.8e-4),
                          dict(params=net.atom.parameters(),lr=.00195)],weight_decay=.026)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=2.e-5)
    weights=torch.tensor([.7,1.6,.7],device=device)
    first=time.time()
    progress=[];best=1.e9;keep=0
    print('Local messages',tag,source,'device',device,flush=True)
    for epoch in range(1,epochs+1):
        net.train()
        split=np.array_split(rng.permutation(len(sq)),167)
        replay=np.array_split(rng.permutation(len(oy)),len(split))
        losses=[]
        for ii,jj in zip(split,replay):
            pack=g.batch(np.concatenate((ii,len(sq)+jj)))
            ix,jx=cuda_args((ii,jj),device)
            opt.zero_grad(set_to_none=True)
            vals=[torch.cat((t[ix],r[jx])) for t,r in zip(a,o)]
            prev,q,l,u=net(pack,*vals)
            n=len(ix);d=u[:n];t=sy[ix];sc=q[:n]
            law=F.softmax(d,1)
            rps=torch.sum((torch.cumsum(law,1)-cd[ix]).square(),1).mean()/len(GRID)
            ent=-(F.log_softmax(d,1)*dist[ix]).sum(1).mean()
            ce=F.binary_cross_entropy_with_logits(l[:n],t.clamp_min(0),reduction='none')
            loss=(ce*weights*(t>=0)).sum()/(t>=0).sum()
            err=F.smooth_l1_loss(sc,sq[ix],beta=.22)
            e=prev[n:].gather(1,ot[jx,None]).flatten()-oy[jx]
            e=torch.where(osign[jx]==0,e,torch.relu(-osign[jx]*e))
            old=(F.smooth_l1_loss(e,torch.zeros_like(e),reduction='none',beta=.6)*ow[jx]).mean()
            loss+=.55*err+.14*rank_loss(sc,sq[ix])+1.18*old+2.65*rps+.19*ent
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step();losses.append(loss.detach())
        decay.step()
        net.eval()
        stats,outputs=evaluate(net,banks,sets)
        progress.append(dict(epoch=epoch,train=torch.stack(losses).mean().item(),**stats))
        if stats['score']<best:
            best=stats['score'];keep=epoch;selected=copy.deepcopy(net.state_dict())
        if epoch==1 or epoch%4==0:
            print(tag,'epoch',epoch,'best',keep,'score',round(best,5),'AUC',round(stats['auc'][1],4),
                  'mae50',round(stats['mae50'],4),'s',round(time.time()-first,1),'peak MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
        if epoch>=17 and epoch-keep>=10:break
    net.load_state_dict(selected);net.eval()
    report,dev=evaluate(net,banks,sets)
    save_head(net,tag)
    np.savez(TRIAL/(tag+'-dev.npz'),**dev)
    diff=sum(float((x.detach()-y).square().sum()) for x,y in zip(net.atom.parameters(),before))**.5
    save(TRIAL/(tag+'.json'),dict(tag=tag,parent=source,source_hash=sha(TRIAL/(source+'.npz')),atom_change_l2=diff,
         architecture=dict(**net.cfg,atom_width=dim,steps=depth),epochs=epochs,history=progress,best=progress[keep-1],seconds=time.time()-first))
    print('Selected',tag,keep,'AUC10',report['auc'][1],'median',report['mae50'],'IS',report['interval_score'],flush=True)
def main(args):
    guard()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.235)
    torch.set_num_threads(2)
    st=dict(np.load(V13/'norm.npz'))
    rows=assay_rows('fit');devrows=assay_rows('dev')
    labels=assay_labels(rows)
    assert labels[1].all()
    a=block_arrays(rows,st,device);v=block_arrays(devrows,st,device)
    old=history('fit');od=history('dev')
    o=block_arrays(old,st,device,True);ov=block_arrays(od,st,device,True)
    f=Cache('fit',rows+old,device)
    dv=Cache('dev',devrows+od,device)
    sets=cuda_args(labels,device),olddata(old,device),(assay_labels(devrows),od)
    del rows,old
    gc.collect()
    for z in args:
        source,width,depth,seed,n=z.split(':')
        fit(source,int(width),int(depth),int(seed),int(n),(a,o,f,v,ov,dv),sets,device)
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    with threadpool_limits(limits=2):main(sys.argv[1:])
