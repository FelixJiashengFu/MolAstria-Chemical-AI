"""Fit a literature / buffer routing probability with no measured outcomes in the classifier."""
from base14 import *
from parent14 import get
from devstudy import rank,auc
from boost14 import export
from molsol.transfer14 import tree_scores
from catboost import CatBoostClassifier
from scipy.special import expit
def build():
    guard()
    old=get('legacy','dev')
    levels=np.load(OLD/'cache/dev_ensemble.npz')['point']
    sel=np.load(V13/'selected.npy')
    target=history('dev')
    y=np.array([r['y'] for r in target])
    mask={k:np.array([r['task']==k for r in target]) for k in TASKS[:3]}
    near=mask['buffer']|mask['solution']
    pwater=old['mix'][:,0]
    def extract(part):
        rows=[r for r in history(part) if r['rel']=='=']
        a=dict(np.load(C/f'aux-{part}.npz'))
        idx=np.array([r['task'] in ('buffer','solution') for r in rows]) if part=='fit' else np.ones(len(rows),bool)
        b=np.unpackbits(a['b'][idx],axis=1)[:,sel]
        label=np.array([r['task']=='buffer' for r in rows],'f')
        return np.column_stack((a['d'][idx],a['pc'][idx,:64],b)),label[idx]
    x,t=extract('fit')
    d,v=extract('dev')
    print('Fit counts',x.shape,t.sum(),d.shape,flush=True)
    params=dict(iterations=1250,learning_rate=.072,depth=5,l2_leaf_reg=4.8,
                rsm=.62,border_count=48,random_seed=144,allow_writing_files=False,
                verbose=350,thread_count=3,used_ram_limit='700mb')
    model=CatBoostClassifier(**params)
    model.fit(x,t,eval_set=(d[near],v[near]),early_stopping_rounds=85,use_best_model=True)
    export(model,TRIAL/'route.npz')
    score=tree_scores(d,dict(np.load(TRIAL/'route.npz')))
    assert abs(score-model.predict(d,prediction_type='RawFormulaVal',thread_count=2)).max()<1e-7
    np.save(TRIAL/'route-dev.npy',score)
    save(RES/'route.json',dict(auc=auc(v[near],score[near]),n_trees=model.tree_count_,settings=params))
    print('route auc',auc(v[near],score[near]))
    data=[]
    for temp in [0.,.5,.75,1.,1.25]:
        for add in ([.55,.65,.75,.8,.9,1.] if not temp else [-.6,0.,.4,.8]):
            buffer=expit(score*temp+add) if temp else np.full(len(d),add)
            for f in ([.5,1.] if temp else [1.]):
                g=.9+f*(buffer-.9)
                p=pwater*levels[:,0]+(1.-pwater)*((1.-g)*levels[:,1]+g*levels[:,2])
                rec=dict(temp=temp,add=add,strength=f)
                def stats(ix,t):
                    e=p[ix]-y[ix]
                    return dict(mae=float(abs(e).mean()),rho=rank(y[ix],p[ix]),rmse=float(np.sqrt((e*e).mean())),tail=float(abs(e[y[ix]<=-5]).mean()))
                errors=[]
                for task,ix in [*mask.items(),('both',near)]:
                    met=stats(ix,task)
                    rec.update({task+'_'+k:r for k,r in met.items()})
                    errors.append(.85*met['mae']+.08*met['rmse']+.07*met['tail']+.09*(1-met['rho']))
                rec.update(utility=.38*errors[0]+.37*errors[3]+.25*np.mean(errors[1:3]))
                data.append(rec)
    write(RES/'route-dev.csv',data)
    for v in [data[4],*sorted(data,key=lambda r:r['utility'])[:4]]:
        print([round(v[k],4) for k in ['temp','add','strength','water_mae','solution_mae','buffer_mae','both_mae','both_rho','utility']])
if __name__=='__main__':build()
