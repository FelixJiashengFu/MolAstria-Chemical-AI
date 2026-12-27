"""Conventional endpoints, legacy controls and the identity-excluded SolProp panel."""
from stats14 import *
from panels14 import *
def get_values(z,ep):
    if ep in ('water','intrinsic'):return z['old_'+ep],z['old_'+ep+'_half']
    return z[ep+'_pred'],z[ep+'_half']
def table(z,r):
    vals={k:get_values(z,k) for k in ['auto','buffer','water','intrinsic','kinetic','literature']}
    return np.array([[float(vals['literature' if v=='solution' else v][j][i]) for i,v in enumerate(r)] for j in [0,1]])
def cache_panel(engine,kind):
    f=C/f'blind-{kind}.npz'
    index=old.source('test',kind)
    if not f.exists():
        z=export_panel(kind,'test',engine,calibrated=True)
        np.savez(f,**z)
    else:z=dict(np.load(f))
    return for_rows(z,index),index
def run(engine):
    z,index=cache_panel(engine,'legacy')
    ref={r['idx']:r for r in lines(OLD/'results/final-paired.csv')}
    assert len(ref)==len(index)==10162
    records=[ref[f['idx']] for f in index]
    assert [r['key'] for r in records]==z['keys'].tolist()
    field=lambda k:np.array([float(r[k] or "nan") for r in records])
    values=field('y');original=field('v13');width=field('half13')
    relatives=np.array([r['rel'] for r in records])
    targets=np.array([r['endpoint'] for r in records])
    tasks=np.array([r['task'] for r in records])
    panel=np.array([r['panel'] for r in records])
    eq=relatives=='='
    sc=np.array([r['scaffold'] for r in records])
    prior=np.array([z['old_'+e][i] for i,e in enumerate(targets)])
    error=abs(prior-original)
    print('Legacy prediction replay deviation',float(error.max()),float(error.mean()),flush=True)
    assert np.mean(error)<.0002 and np.max(error)<.04
    new,rad=table(z,targets)
    # Old-model baselines use the same 1.3 CPU computation as the 1.4 evaluator. For an
    # unchanged endpoint, avoid attributing device roundoff from archived files to the model.
    oldhalf=np.array([z['old_'+e+'_half'][i] for i,e in enumerate(targets)])
    comparisons={};flat=[]
    def compare(name,end,sel,ys,new,base,rad,half,ss):
        a=ys[sel];b=new[sel];c=base[sel];r=rad[sel];h=half[sel]
        comp=paired_regression(a,b,c,b-r,b+r,c-h,c+h,ss[sel])
        comparisons[name]=comp
        flat.append(wide_record(name,end,comp))
        print(name,end,len(a),'mae',round(comp['parent']['mae'],5),round(comp['current']['mae'],5),
              'coverage',round(comp['current']['coverage'],3),flush=True)
        return comp
    for key in sorted(set(panel[eq])):
        m=(panel==key)&eq
        end,=set(targets[m])
        result=compare(str(key),str(end),m,values,new,prior,rad,oldhalf,sc)
        result['archived_mae13']=float(abs(original-values)[m].mean())
        orig12=field('v12')
        valid=m&np.isfinite(orig12)
        result['legacy_mae12']=float(abs(orig12-values)[valid].mean()) if valid.any() else None
        result['legacy_n12']=int(valid.sum())
    assert eq.sum()==9543 and (~eq).sum()==619
    cue=(panel=='recent')&eq
    for t in ['solution','buffer']:
        m=cue&(tasks==t)
        name='literature' if t=='solution' else 'buffer'
        point,span=get_values(z,name)
        compare('recent_explicit_'+t,name,m,values,point,prior,span,oldhalf,sc)
    # Compare each old limit with the signed distance to its permissible half-line.
    viol=[]
    for group in ['all','solution','buffer','kinetic']:
        m=~eq if group=='all' else (~eq)&(tasks==group)
        row=dict(group=group,n=int(m.sum()))
        for name,arr in [('v13',prior),('v14',new)]:
            diff=np.where(relatives=='>',values-arr,arr-values)
            row[name+'_violation']=float((diff[m]>0).mean())
            row[name+'_distance']=float((np.maximum(diff[m],0)).mean())
        viol.append(row)
    write(RES/'limits.csv',viol)
    qdb=list(lines(OLD/'results/qdb-results.csv'))
    def qfield(k):return np.array([float(r[k]) for r in qdb])
    assert len(qdb)==43
    qpred=qfield('logS')
    default=qfield('upper90')-qpred
    comp=compare('qdb','intrinsic',np.ones(len(qdb),bool),qfield('y'),qpred,qpred,default,default,
                 np.array([r['scaffold'] for r in qdb]))
    comp['unchanged_from_archive']=True
    sol,refs=cache_panel(engine,'sol')
    raw=list(lines(C/'sol_labels.csv'))
    assert [r['idx'] for r in raw]==[r['idx'] for r in refs]
    lab=np.array([float(r['y']) for r in raw])
    groups=np.array([r['scaffold'] for r in refs])
    for end in ('water','auto'):
        estimate,half=get_values(sol,end)
        compare('solprop_'+end,end,np.ones(len(refs),bool),lab,estimate,sol['old_'+end],
                 half,sol['old_'+end+'_half'],groups)
    write(RES/'traditional.csv',flat)
    save(RES/'traditional.json',dict(panels=comparisons,limits=viol,roundtrip_max=float(error.max()),
                roundtrip_mean=float(error.mean()),exact=int(eq.sum()),bounds=int((~eq).sum())))
    np.savez(C/'legacy-scored.npz',keys=z['keys'],pred=new,half=rad,prior=prior,
             prior_half=oldhalf,parts=panel,targets=targets,relation=relatives)
