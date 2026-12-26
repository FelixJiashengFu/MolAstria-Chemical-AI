"""Warm-start the public 1.1 fusion weights, with optional paired supervision."""
import copy, time
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from molsol.neural import lr_factor
from second.continue_train import load_continued
from .base import *
SEEDS=(97,347)
RAND=20261226

def neighbors(x,df):
    from molsol.kernel import tanimoto
    b=x[1].astype('f')
    groups=pd.factorize(df.taut)[0]
    js=[];ws=[]
    for i in range(0,len(b),256):
        sl=slice(i,i+256)
        sim=tanimoto(b[sl],b)
        sim[groups[sl,None]==groups[None,:]]=0
        rank=np.argmax(sim,1)
        js.append(rank)
        ws.append(np.clip((sim.max(1)-.26)/.44,0,1))
    return np.concatenate(js),np.concatenate(ws)

@torch.inference_mode()
def batched(mod,a):
    mod.eval()
    return torch.cat([mod(q).mean(1) for q in a.split(192)])

def parent(device):
    return [load_continued(s,'gated',device) for s in SEEDS]

def update_stat(models,teachers):
    out={}
    for s,m,t in zip(SEEDS,models,teachers):
        changed=sum(int((u!=v).sum()) for u,v in zip(m.parameters(),t.parameters()))
        length=float(sum((u.detach()-v.detach()).square().sum() for u,v in zip(m.parameters(),t.parameters())).sqrt())
        core=sum(int((u!=v).sum()) for u,v in zip(m.parent.parameters(),t.parent.parameters()))
        assert length>0 and changed>0 and core>0
        out[s]=dict(changed=changed,l2=length,core_changed=core,parameters=sum(p.numel() for p in t.parameters()))
    return out

def fit(tag,extended=False,paired=False,epochs=26,distill=.2,peak=6e-5,amount=.36):
    t0=time.time()
    if (RESULTS/'model.lock.json').exists():raise RuntimeError('locked')
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':torch.cuda.set_per_process_memory_fraction(.45)
    torch.manual_seed(RAND)
    df,x,y=replay()
    n=len(y)
    wt=np.where(df.unit_flag,.10,1.)*np.where(df.base=='epa',1.8,1.)
    val,vx=legacy('epa_dev')
    yy=old_y('epa_dev')
    mat=np.load(EPA/'forecast.npz')['values'][val.id].copy()
    mu=mat@W
    n_dev=len(val)
    if extended:
        gate_lock('split.lock')
        ex,xx=new_data('train')
        ey=new_y('train')
        df=pd.concat([df,ex],ignore_index=True)
        x=cat(x,xx); y=np.r_[y,ey];wt=np.r_[wt,ex.quality]
        nd,dx=new_data('dev')
        ny=new_y('dev')
        vx=cat(vx,dx)
    print(tag,len(y),'train',len(vx[0]),'dev',dev,flush=True)
    inp=torch.as_tensor(raw(x),device=dev)
    va=torch.as_tensor(raw(vx),device=dev)
    labels=torch.tensor(y,dtype=torch.float32,device=dev)
    w=torch.as_tensor(wt,dtype=torch.float32,device=dev)
    if paired:
        nn_idx,nn_w=neighbors(x,df)
        pair=torch.as_tensor(nn_idx,device=dev,dtype=torch.long)
        # Only within-source differences are used in the auxiliary contrast.
        dom=np.r_[np.zeros(n),np.ones(len(y)-n)]
        pairw=torch.as_tensor(nn_w*(dom==dom[nn_idx]),device=dev,dtype=torch.float32)*torch.minimum(w,w[pair])
    teachers=parent(dev)
    models=parent(dev)
    original=torch.stack([batched(m,inp[:n]) for m in teachers])
    before=torch.stack([batched(m,va) for m in teachers]).mean(0).cpu().numpy()
    np.testing.assert_allclose(before[:n_dev],mat[:,2],atol=3e-5)
    for a,b in zip(teachers,models):
        for k,v in a.state_dict().items():assert torch.equal(v,b.state_dict()[k])
        with torch.no_grad():assert torch.equal(a(va[:64]),b(va[:64]))
    print('Two strict v1.1 parents. Initial max deviation 0.0',flush=True)
    report=dict(tag=tag,parent={f'gated_{s}.pt':sha256(TUNED/f'gated_{s}.pt') for s in SEEDS},step0=0,
                device=dev,seed=RAND,n_replay=n,n_external=len(y)-n,training=dict(epochs=epochs,distill=distill,peak_lr=peak,
                auxiliary_pairs=paired,new_fraction=amount if extended else 0,optimizer='AdamW reset',weight_decay=.015),
                baseline_dev=scores(yy,mu),history=[])
    if extended:report['baseline_chembl_fusion']=scores(ny,before[n_dev:])
    params=[{'params':[p for m in models for k,p in m.named_parameters() if k.startswith('parent.')]},
            {'params':[p for m in models for k,p in m.named_parameters() if not k.startswith('parent.')]}]
    flat=[p for g in params for p in g['params']]
    opt=torch.optim.AdamW(params,lr=peak,weight_decay=.015,fused=dev=='cuda')
    best=np.inf; use=None
    nb=max(math.ceil(n/192),math.ceil((len(y)-n)/180)) if extended else math.ceil(n/210)
    for ep in range(epochs):
        for m in models:m.train()
        for group,top in zip(opt.param_groups,[peak,peak*3.5]):group['lr']=top*lr_factor(ep,epochs)
        legacy_batches=torch.randperm(n,device=dev).tensor_split(nb)
        if extended:extra_batches=(torch.randperm(len(y)-n,device=dev)+n).tensor_split(nb)
        losses=[]
        for j,ix in enumerate(legacy_batches):
            nb0=len(ix)
            if extended:ix=torch.cat([ix,extra_batches[j]])
            opt.zero_grad(set_to_none=True)
            # Separate per-domain means avoid making the learning rate depend on pool size.
            wi=w[ix]
            total=0.
            for mi,mod in enumerate(models):
                pred=mod(inp[ix])
                err=F.smooth_l1_loss(pred,labels[ix,None].expand_as(pred),beta=.5 if mi==0 else .85,reduction='none').mean(1)
                loss=((wi[:nb0]*err[:nb0]).sum()/wi[:nb0].sum())
                hold=(pred[:nb0].mean(1)-original[mi,ix[:nb0]]).square()
                loss=loss+distill*(wi[:nb0]*hold).sum()/wi[:nb0].sum()
                if extended:
                    fresh=(wi[nb0:]*err[nb0:]).sum()/wi[nb0:].sum().clamp_min(.01)
                    loss=(1-amount)*loss+amount*fresh
                if paired:
                    jj=pair[ix]
                    diff=pred.mean(1)-mod(inp[jj]).mean(1)
                    per_pair=F.smooth_l1_loss(diff,labels[ix]-labels[jj],beta=.68,reduction='none')
                    loss=loss+.14*(pairw[ix]*per_pair).mean()
                total=total+loss*.5
            total.backward()
            torch.nn.utils.clip_grad_norm_(flat,2.,error_if_nonfinite=True)
            opt.step()
            losses.append(total.detach())
        pred=torch.stack([batched(m,va) for m in models]).mean(0).cpu().numpy()
        main=scores(yy,mu+W[2]*(pred[:n_dev]-mat[:,2]))
        key=main['mae']+.2*main['rmse']
        record=dict(epoch=ep+1,loss=float(torch.stack(losses).mean()),epa=main)
        if extended:
            zz=scores(ny,pred[n_dev:])
            record['chembl_fusion']=zz
            key=.60*key+.40*W[2]*(zz['mae']+.2*zz['rmse'])
        record['objective']=key
        report['history'].append(record)
        if key<best:
            best=key
            report['best']=record
            use=[{k:v.detach().to('cpu',copy=True) for k,v in m.state_dict().items()} for m in models]
        if (ep+1)%5==0 or ep==0:print('epoch',ep+1,'loss',round(record['loss'],5),'EPA dev',round(main['mae'],5),'objective',round(key,6),flush=True)
    target=CACHE/'neural'/tag
    target.mkdir(exist_ok=True,parents=True)
    for s,m,state in zip(SEEDS,models,use):
        torch.save(state,target/f'gated_{s}.pt')
        m.load_state_dict(torch.load(target/f'gated_{s}.pt',weights_only=True,map_location='cpu'),strict=True)
    report['delta']=update_stat(models,teachers)
    report['seconds']=time.time()-t0
    report['peak_mib']=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0
    dump(RESULTS/('nn_'+tag+'.json'),report)
    print('Selected',tag,report['best'],report['delta'],flush=True)

if __name__=='__main__':
    import sys
    with threadpool_limits(limits=6):
        if 'new' in sys.argv:
            fit('transfer',True,False,epochs=28,distill=.20,peak=.00010,amount=.50)
            fit('relative',True,True,epochs=26,distill=.16,peak=.00014,amount=.65)
            fit('conservative',True,True,epochs=24,distill=.35,peak=.00008,amount=.32)
        else:
            fit('replay',False,False,epochs=24,distill=.18,peak=.00006)
            fit('paired',False,True,epochs=26,distill=.30,peak=.00007)
