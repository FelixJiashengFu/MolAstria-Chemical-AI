"""Continue both published tree ensembles; learn structural overlap without test labels."""
from catboost import CatBoostRegressor,CatBoostClassifier
from threadpoolctl import threadpool_limits
from .base import *
from .panels import DEV,get_set,truth

def project(x):
    d,_,h,r=x
    with np.load(ART/'tab3d.npz') as s:
        return np.column_stack([d[:,s['cols']]]+
            [v@s[f'pca{j}'].T-s[f'mean{j}']@s[f'pca{j}'].T for j,v in enumerate([h,r])])
def design(x):
    return np.column_stack((x[0],x[1][:,load(ART/'hybrid_bits.json')]))
def run():
    gate_lock('split.lock')
    if (RESULTS/'decision.lock.json').exists():raise RuntimeError('model already selected')
    check_parent()
    info={}
    fit,x0,y0=replay()
    d,xn=new_data('train');yn=new_y('train')
    z=np.vstack((project(x0),project(xn)))
    assert z.shape[1]==85 and np.isfinite(z).all()
    # Ensure this projection matches the published 1.1 context transform.
    old=np.vstack([np.load(ART/'tab3d.npz')['tx'],np.load(TUNED/'context_extension.npz')['x']])
    err=float(abs(z[:len(y0)]-old).max())
    assert err<.001
    info.update(context_max_change_roundoff=err,n_old=len(fit),n_new=len(d),y_median=np.median(yn))
    np.savez_compressed(OUT/'extension.npz',x=xn[0],b=np.packbits(xn[1],axis=1),h3=xn[3],tx=z[len(y0):],ty=yn)
    table=d[['smiles','key','scaffold','lines','source','channel','molecule','assays','docs','ph','year']].copy()
    table['logS']=yn
    table.to_csv(OUT/'records.csv',index=False)
    label=np.r_[np.zeros(len(y0)),np.ones(len(yn))]
    route=CatBoostClassifier(iterations=220,depth=5,learning_rate=.066,l2_leaf_reg=7,
                random_seed=1226,thread_count=5,auto_class_weights='Balanced',task_type='CPU',
                verbose=False,allow_writing_files=False)
    route.fit(z,label)
    route.save_model(str(OUT/'structure.cbm'))
    del z,old
    oldmat,newmat=design(x0),design(xn)
    features=np.vstack([oldmat,newmat])
    del oldmat,newmat
    del x0,xn
    labels=np.r_[y0,yn]
    w0=np.where(fit.unit_flag,.1,1.)*np.where(fit.base=='epa',1.6,1.)
    w1=d.quality.to_numpy().astype('d')
    weights=np.r_[w0/w0.mean(),1.30*w1/w1.mean()]
    stages=[150,350,650,950]
    queries={k:design(get_set(k)[1]) for k in DEV}
    probe=np.vstack([q[:80] for q in queries.values()])
    predictions={k:[] for k in DEV}
    checks={}
    print('Input',features.shape,'Projection',err,flush=True)
    for seed,depth in [(7,6),(71,8)]:
        base=CatBoostRegressor().load_model(str(TUNED/f'hybrid_{seed}.cbm'))
        model=CatBoostRegressor(iterations=max(stages),depth=depth,learning_rate=.038,l2_leaf_reg=7,
                random_seed=seed,thread_count=6,task_type='CPU',verbose=150,allow_writing_files=False,
                loss_function='RMSE',rsm=.65)
        model.fit(features,labels,sample_weight=weights,init_model=base)
        assert model.tree_count_==base.tree_count_+max(stages)
        prefix=model.predict(probe,ntree_end=base.tree_count_,thread_count=3)
        init=base.predict(probe,thread_count=3)
        np.testing.assert_allclose(prefix,init,atol=2e-7)
        checks[seed]=dict(before=base.tree_count_,after=model.tree_count_,prefix_diff=float(np.max(abs(prefix-init))))
        model.save_model(str(CACHE/f'trees_{seed}.cbm'))
        for k,mat in queries.items():
            predictions[k].append(np.column_stack([model.predict(mat,ntree_end=base.tree_count_+s,thread_count=3) for s in stages]))
    info['tree_counts']=checks
    all_scores=[]
    for i,s in enumerate(stages):
        metrics={k:scores(truth(k),np.mean(predictions[k],0)[:,i]) for k in DEV}
        # This is the extended expert. Preserve the parent separately for predominantly old chemistry.
        obj=sum(w*(metrics[k]['mae']+.2*metrics[k]['rmse']) for w,k in zip([.12,.88],DEV))
        all_scores.append(dict(stage=s,metrics=metrics,objective=obj))
        print('trees',s,round(obj,5),{k:round(v['mae'],5) for k,v in metrics.items()},flush=True)
    best=min(all_scores,key=lambda d:d['objective'])['stage']
    for seed in (7,71):
        m=CatBoostRegressor().load_model(str(CACHE/f'trees_{seed}.cbm'))
        m.shrink(ntree_end=checks[seed]['before']+best)
        assert m.tree_count_==checks[seed]['before']+best
        m.save_model(str(OUT/f'hybrid_{seed}.cbm'))
        checks[seed]['deployed']=m.tree_count_
    info.update(stages=all_scores,selected=best,weight_new=1.30)
    dump(RESULTS/'trees.json',info)
    print('Selected',best,checks)
if __name__=='__main__':
    with threadpool_limits(5):run()
