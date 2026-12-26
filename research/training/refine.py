"""Extend the search only when the development objective is still improving at the boundary."""
import gc
from .trees import design
from .base import *
from .panels import DEV,get_set,truth
from catboost import CatBoostRegressor
def extend_trees():
    info=load(RESULTS/'trees.json')
    if info.get('second_pass') or info['selected']!=950:return
    if (RESULTS/'decision.lock.json').exists():raise RuntimeError('locked')
    print('Boundary optimum at 950, continuing each 1.1 tree chain',flush=True)
    fit,old,y0=replay()
    a=design(old);del old
    tr,xn=new_data('train')
    X=np.vstack([a,design(xn)]);del xn,a
    y=np.r_[y0,new_y('train')]
    w0=np.where(fit.unit_flag,.10,1.)*np.where(fit.base=='epa',1.6,1.)
    w1=tr.quality.to_numpy().astype('d')
    sw=np.r_[w0/w0.mean(),1.3*w1/w1.mean()]
    query={k:design(get_set(k)[1]) for k in DEV}
    probe=np.vstack([q[:100] for q in query.values()])
    stages=[1250,1600,2050,2600,3250,3950]
    preds={k:[] for k in DEV}
    for seed,depth in ((7,6),(71,8)):
        orig=CatBoostRegressor().load_model(str(TUNED/f'hybrid_{seed}.cbm'))
        prev=CatBoostRegressor().load_model(str(CACHE/f'trees_{seed}.cbm'))
        assert prev.tree_count_==orig.tree_count_+950
        dst=CACHE/f'long_{seed}.cbm'
        chk=dst.with_suffix('.json')
        meta=dict(init=sha256(CACHE/f'trees_{seed}.cbm'),split=sha256(RESULTS/'split.lock.json'),code=sha256(Path(__file__)))
        if dst.is_file() and chk.is_file() and load(chk)==dict(**meta,sha=sha256(dst)):
            m=CatBoostRegressor().load_model(str(dst))
        else:
            m=CatBoostRegressor(iterations=max(stages)-950,depth=depth,learning_rate=.040,l2_leaf_reg=7,
                random_seed=seed+12000,thread_count=6,task_type='CPU',verbose=400,allow_writing_files=False,
                loss_function='RMSE',rsm=.65)
            m.fit(X,y,sample_weight=sw,init_model=prev)
            m.save_model(str(dst))
            dump(chk,dict(**meta,sha=sha256(dst)))
        assert m.tree_count_==orig.tree_count_+max(stages)
        for prefix in (orig,prev):
            np.testing.assert_allclose(m.predict(probe,ntree_end=prefix.tree_count_,thread_count=4),
                                       prefix.predict(probe,thread_count=4),rtol=1e-7,atol=1e-7)
        for k in DEV:
            preds[k].append(np.column_stack([m.predict(query[k],ntree_end=orig.tree_count_+s,thread_count=4) for s in stages]))
    for j,s in enumerate(stages):
        st={k:scores(truth(k),np.mean(preds[k],0)[:,j]) for k in DEV}
        value=sum(w*(st[k]['mae']+.20*st[k]['rmse']) for w,k in zip([.12,.88],DEV))
        print('trees',s,'dev',round(value,6),{k:round(v['mae'],5) for k,v in st.items()},flush=True)
        info['stages'].append(dict(stage=s,metrics=st,objective=value))
    best=min(info['stages'],key=lambda a:a['objective'])
    # Favor the smaller increment on a near tie.
    chosen=min(a['stage'] for a in info['stages'] if a['objective']<=best['objective']+.0005)
    for seed in (7,71):
        f=CACHE/f'long_{seed}.cbm'
        m=CatBoostRegressor().load_model(str(f))
        prev=info['tree_counts'][str(seed)]
        prev['after']=m.tree_count_
        m.shrink(ntree_end=prev['before']+chosen)
        prev['deployed']=m.tree_count_
        m.save_model(str(OUT/f'hybrid_{seed}.cbm'))
    info.update(second_pass=True,selected=chosen,reason='Development minimum reached search boundary. New stopping grid frozen before calibration and test.')
    dump(RESULTS/'trees.json',info)
    print('Second pass selected',chosen,flush=True)
def extended_nn():
    from .continue_nn import fit
    fn=RESULTS/'nn_long.json'
    if fn.is_file() and all((CACHE/'neural/long'/f'gated_{s}.pt').is_file() for s in (97,347)):return
    fit('long',True,False,epochs=62,distill=.16,peak=.00018,amount=.72)

def run():
    import torch
    extend_trees()
    gc.collect()
    extended_nn()
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
