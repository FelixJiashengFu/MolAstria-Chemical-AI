"""Development study of auxiliary response features from the single-assay controls.
Use only exact historical outcomes in the kernel fit. Mixture selection uses no test outcomes.
"""
from base14 import *
from molsol.screen_math import predictions
from molsol.transfer14 import phenotype,PHYS_IDX,gram
from molsol.endpoint_nets import transform
from molsol.endpoint_kernel import graph_scores,packed_vectors,similarity
from molsol.chemistry import NAMES
from devstudy import rank
import time,torch,gc
def features(rows,models):
    stats=dict(np.load(V13/'norm.npz'))
    pca=dict(np.load(V13/'pca.npz'))
    acc=collections.defaultdict(list)
    for i in range(0,len(rows),384):
        sub=rows[i:i+384]
        x,b,h=prev_matrix(sub)
        feats=transform(x,b,h,stats)
        pred=predictions(feats,x[:,NAMES.index('MolWt')],models)
        pc=graph_scores(feats[1],pca).astype('f')
        v=phenotype(pred,x)
        for k,t in dict(v=v,d=feats[0],pc=pc,b=np.packbits(b,axis=1),prior=feats[3],logits=pred['logits'],q=pred['q']).items():
            acc[k].append(t)
    return {k:np.concatenate(v) for k,v in acc.items()}
def prepare():
    heads=sorted(f.stem for f in TRIAL.glob('only*json'))
    assert len(heads)==6
    for name in ('fit','dev'):
        output=C/f'aux-{name}.npz'
        rows=[r for r in history(name) if r['rel']=='=']
        ids=[r['key'] for r in rows]
        if not output.exists():
            m=[dict(np.load(TRIAL/(tag+'.npz'))) for tag in heads]
            data=features(rows,m)
            np.savez(output,**data,keys=np.array(ids),heads=np.array(heads))
            del data,m
        with np.load(output) as t:
            assert t['keys'].tolist()==ids and t['heads'].tolist()==heads
            if name=='fit':
                assert [r['key'] for r in lines(V13/'references.csv')]==ids
                with np.load(V13/'bank.npz') as b:
                    assert np.array_equal(t['b'],b['b'])
                    print('v13 bank fit alignment',abs(t['d']-b['x']).max(),abs(t['pc'].astype('f2')-b['h']).max())
def calc(x,h,v,b,device,gain):
    n=len(x)
    gram=torch.empty((n,n),device=device)
    fp=b.float()
    sc=fp.sum(1)
    phys=x[:,PHYS_IDX]
    for i in range(0,n,256):
        sl=slice(i,i+256)
        pair=fp[sl]@fp.T
        sim=pair/torch.clamp(sc[sl,None]+sc[None,:]-pair,min=1.)
        out=.90*sim+.63
        for z,wt,lin in [(x,.35,.06),(h,.57,.10),(phys,.51,.17),(v,gain*.61,gain*.66)]:
            prod=(z[sl]@z.T)/z.size(1)
            ss=z.square().mean(1)
            dist=ss[sl,None]+ss[None,:]-2*prod
            out+=lin*prod+wt/(1+.85*dist.clamp_min_(0))
            if z is v:out+=.31*gain*prod*sim
        gram[sl]=out
    return gram
def solve():
    st=time.time()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.235)
    torch.set_num_threads(2)
    tr=[r for r in history('fit') if r['rel']=='='];dev=history('dev')
    fit=dict(np.load(C/'aux-fit.npz'));val=dict(np.load(C/'aux-dev.npz'))
    fit['pc']=fit['pc'].astype('f2').astype('f')
    saved=[]
    for j,task in enumerate(TASKS):
        fids=np.flatnonzero([r['task']==task for r in tr]);vids=np.flatnonzero([r['task']==task for r in dev])
        y=np.array([float(tr[i]['y']) for i in fids],'f')
        w=np.array([float(tr[i]['weight']) for i in fids],'f').clip(.10,3.)
        ref=np.array([float(dev[i]['y']) for i in vids])
        baseline=val['prior'][vids,j]
        train=[fit[k][fids] for k in ['d','pc','v']]
        dx=[val[k][vids] for k in ['d','pc','v']]
        conv=lambda x:torch.as_tensor(x,device=device)
        x,h,v=map(conv,train)
        b=conv(np.unpackbits(fit['b'][fids],axis=1))
        target=conv(y-fit['prior'][fids,j])
        sim=similarity(np.unpackbits(val['b'][vids],axis=1),packed_vectors(fit['b'][fids]))
        weights=conv(w)
        output={};testing={}
        for gain in [0.,.6,2.5]:
            k=calc(x,h,v,b,device,gain)
            test=gram(*dx,sim,*train,gain)
            for reg in [.18,.60,1.65]:
                name='v%d-r%d'%(round(gain*10),round(reg*100))
                # Solve first with quality weights. Then reweight large leave-one-out proxies.
                adjust=torch.ones(len(fids),device=device)
                for iteration in range(2):
                    penalty=reg/(weights*adjust)
                    k.diagonal().add_(penalty)
                    a=torch.linalg.cholesky(k)
                    u=torch.cholesky_solve(target[:,None],a)[:,0]
                    del a
                    k.diagonal().sub_(penalty)
                    adjust=(1.2/(u*penalty).abs().clamp_min_(1.2)).clamp_min_(.15)
                output[name]=u.cpu().numpy()
                testing[name]=test@output[name]+baseline
                err=testing[name]-ref
                saved.append(dict(task=task,name=name,ridge=reg,gain=gain,mae=float(abs(err).mean()),
                                  tail=float(abs(err[ref<=-5]).mean()),rmse=float(np.sqrt((err**2).mean())),rho=rank(ref,testing[name])))
            del k,test
            gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
        np.savez(TRIAL/f'kernel-{task}.npz',**output)
        np.savez(TRIAL/f'kernel-{task}-dev.npz',**testing)
        print(task,len(fids),'best',min(saved[-9:],key=lambda s:s['mae']),'elapsed',round(time.time()-st,1),flush=True)
        del sim,x,h,v,b,target
    write(RES/'legacy-kernels.csv',saved)
if __name__=='__main__':
    guard()
    prepare()
    solve()
