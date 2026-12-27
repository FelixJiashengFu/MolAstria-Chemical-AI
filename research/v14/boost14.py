"""Complementary numerical controls. Select tree length on the development split."""
from base14 import *
import gc,time,tempfile
from scipy.stats import rankdata
from catboost import CatBoostClassifier,CatBoostRegressor
def auc(y,p):
    mask=y>=0
    good=y[mask]==1;n=good.sum();m=len(good)-n
    return float((rankdata(p[mask])[good].sum()-n*(n+1)/2)/(n*m))
def matrix(rows):
    norm=dict(np.load(V13/'norm.npz'))
    pca=dict(np.load(V13/'pca.npz'))
    sel=np.load(V13/'selected.npy')
    batch=[]
    for j in range(0,len(rows),384):
        x,b,h=axy([r['idx'] for r in rows[j:j+384]])
        d=np.clip((x-norm['dm'])/norm['ds'],-5,5).astype('f')
        g=np.clip((h-norm['hm'])/norm['hs'],-6,6).astype('f')
        pc=((g@pca['pc'].T)/pca['strength']).clip(-9,9).astype('f')
        batch.append(np.column_stack((d,pc[:,:64],b[:,sel])).astype('f'))
    return np.vstack(batch)
def export(model,dest):
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'view.json'
        model.save_model(str(path),format='json')
        info=load(path)
    mapping={z['feature_index']:z['flat_feature_index'] for z in info['features_info']['float_features']}
    trees=info['oblivious_trees'];n=max(len(t['splits'] or []) for t in trees)
    ix=np.zeros((len(trees),n),dtype=np.int32)
    borders=np.full_like(ix,np.inf,dtype=np.float32)
    counts=model.get_tree_leaf_counts()
    starts=(np.cumsum(counts)-counts).astype(np.int32)
    leaves=model.get_leaf_values()
    assert len(leaves)==sum(map(int,counts))
    for i,t in enumerate(trees):
        tests=t['splits'] or []
        assert 1<<len(tests)==counts[i]
        for j,r in enumerate(tests):
            assert r['split_type']=='FloatFeature'
            ix[i,j]=mapping[r['float_feature_index']]
            borders[i,j]=r['border']
    scale,bias=model.get_scale_and_bias()
    np.savez_compressed(dest,starts=starts,features=ix,borders=borders,leaves=leaves,scale=float(scale),bias=float(bias))
def train():
    guard()
    a,b=assay_rows('fit'),assay_rows('dev')
    q,ok,l,_=assay_labels(a)
    v,valid,vl,_=assay_labels(b)
    assert ok.all() and valid.all() and (l[:,1]>=0).all() and (vl[:,1]>=0).all()
    x,d=matrix(a),matrix(b)
    print('Secondary training',x.shape,d.shape,flush=True)
    for target in ['q','center']:
        name='boost-'+target
        if (TRIAL/(name+'.json')).exists():continue
        settings=dict(iterations=1450,learning_rate=.068,depth=6,l2_leaf_reg=3.8,
                      random_seed=176,border_count=50,rsm=.56,thread_count=3,
                      allow_writing_files=False,verbose=300,used_ram_limit='750mb')
        if target=='q':
            est=CatBoostRegressor(loss_function='RMSE',eval_metric='MAE',**settings)
            y,vset=q,v
        else:
            est=CatBoostClassifier(loss_function='Logloss',eval_metric='Logloss',**settings)
            y,vset=l[:,1],vl[:,1]
        est.fit(x,y,eval_set=(d,vset),early_stopping_rounds=105,use_best_model=True)
        p=est.predict(d,prediction_type='RawFormulaVal',thread_count=2).astype(float)
        export(est,TRIAL/(name+'.npz'))
        np.save(TRIAL/(name+'-dev.npy'),p)
        result=dict(n_trees=est.tree_count_,best=est.get_best_score(),parameters=settings,
                    auc10=auc(vl[:,1],p),mae=float(abs(v-p).mean()) if target=='q' else None)
        print(name,result,flush=True);save(TRIAL/(name+'.json'),result)
        del est;gc.collect()
if __name__=='__main__':train()
