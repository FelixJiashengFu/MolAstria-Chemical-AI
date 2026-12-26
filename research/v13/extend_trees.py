"""The first CatBoost sweep reached its epoch ceiling. Extend and check the original prefix."""
from kernels import *
from catboost import CatBoostRegressor
def main():
    guard_fit()
    df,train,dev,val=setup()
    x,b,h,p=train
    dx,bb,hh,pp=val
    selected=np.load(WORK/'selected.npy')
    ti,di=target(df),target(dev)
    X=columns(features_for_trees(x,b,h,selected),ti)
    valid=features_for_trees(dx,bb,hh,selected)
    valX=columns(valid,di)
    yd=df.y.values-p[np.arange(len(df)),ti]
    vy=dev.y.values-pp[np.arange(len(dev)),di]
    w=df.weight.to_numpy()*np.array([1.15,1.,1.,1.7,1.35])[ti]
    for name,depth,rate,seed in [('tree6',6,.045,492),('tree7',7,.04,197)]:
        prefix=CatBoostRegressor().load_model(str(WORK/(name+'.cbm')))
        base=prefix.tree_count_
        dest=WORK/('continued-'+name+'.cbm')
        if dest.exists():model=CatBoostRegressor().load_model(str(dest))
        else:
            model=CatBoostRegressor(loss_function='RMSE',iterations=4700,learning_rate=rate,depth=depth,
                    random_seed=seed+71,thread_count=5,allow_writing_files=False,l2_leaf_reg=4,
                    border_count=96,rsm=.42,verbose=900,od_type='Iter',od_wait=380,use_best_model=True)
            model.fit(X,yd,sample_weight=w,eval_set=(valX,vy),init_model=prefix)
            model.save_model(str(dest))
        diff=abs(prefix.predict(valX,thread_count=4)-model.predict(valX,ntree_end=base,thread_count=4)).max()
        assert diff<1.e-8
        trial=[]
        budget=model.tree_count_
        for it in sorted(set([*range(base,budget,550),budget])):
            pred=boosted(model,valid,pp,it)
            scores=devstat(dev,pred)
            v=sum(k*scores[t]['score'] for k,t in zip([.26,.13,.16,.27,.18],TAGS))
            trial.append(dict(trees=it,score=v,dev=scores))
        best=min(trial,key=lambda x:x['score'])
        print(name,base,budget,best['trees'],trial[0]['score'],best['score'])
        if best['trees']!=budget:model.shrink(best['trees'])
        model.save_model(str(WORK/(name+'x.cbm')))
        np.savez(WORK/(name+'x-dev.npz'),mu=boosted(model,valid,pp))
        dump(WORK/(name+'x.json'),dict(prefix=base,prefix_delta=diff,search=trial,best=best))
if __name__=='__main__':
    with threadpool_limits(4):main()
