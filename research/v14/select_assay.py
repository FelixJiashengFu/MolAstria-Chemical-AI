"""Select the ensemble on the development lane. No assay evaluation labels in this step."""
from devstudy import *
from molsol.transfer14 import tree_scores
from split import stable
def records():
    runs=[]
    for p in sorted(TRIAL.glob('*.json')):
        info=load(p)
        if not 'tag' in info:continue
        tech='atom' if 'atom_change_l2' in info else ('law' if p.stem.startswith('law') else ('single' if p.stem.startswith('only') else 'mtl'))
        row=dict(tag=p.stem,type=tech,parent=info.get('parent') or 'scratch',epoch=info['best']['epoch'],
                 fitted_epochs=len(info['history']),elapsed=round(info['seconds'],2),l2=info.get('atom_change_l2',info.get('change_l2','')),
                 zero_step=info.get('zero_step_max') if info.get('zero_step_max') is not None else '',
                 sha256=sha(p.with_suffix('.npz')))
        runs.append(row)
    return runs
def study():
    guard()
    rr=assay_rows('dev')
    q,valid,y,mw=assay_labels(rr)
    assert valid.all()
    fold=np.array([int(stable('audit/'+r['scaffold'])*5) for r in rr])
    sets=groups()
    only=sorted(f.stem for f in TRIAL.glob('only*.json'));assert len(only)==6
    sets['single']=only
    sets['fusion']=sets['law']+only
    sets['fusion+atom']=sets['fusion']+sets['atom']
    sets['fusion+cold']=sets['mixed']+only
    sets['fusion-lite']=sets['small']+[only[i] for i in [0,1,3,5]]
    sets['full']=sets['updated']+only+sets['cold_rank']+sets['atom']
    center=np.load(TRIAL/'boost-center-dev.npy')
    runs=records()
    for row in runs:
        h=hmetrics(q,valid,y,pool([row['tag']]))
        row.update({k:h.get(k,'') for k in ('auc1','auc10','auc30','brier','err','corr','mae50','rho','iscore','cover')})
    write(RES/'training.csv',runs)
    choice=[]
    for k,g in sets.items():
        z=pool(g)
        if 'mass' not in z:continue
        for t in (0.,.1,.2,.3,.4):
            logits=z['logits']+t*(center-z['logits'][:,1])[:,None]
            h=hmetrics(q,valid,y,dict(z,logits=logits))
            overview=[auc(y[fold==f,1],logits[fold==f,1]) for f in range(5)]
            primary=h['auc10']+.16*(h['auc1']+h['auc30'])-.32*h['brier']-.32*h['mae50']-.012*h['iscore']
            choice.append(dict(name=k,n_models=len(g),boost=t,utility=primary,**h,**{f'fold{j}':v for j,v in enumerate(overview)}))
    write(RES/'dev-ensembles.csv',choice)
    save(RES/'groups.json',sets)
    for k in sets:
        cand=[r for r in choice if r['name']==k]
        if not cand:continue
        opt=max(cand,key=lambda v:v['utility'])
        print(k, opt['n_models'], opt['boost'],*[round(opt[a],5) for a in ('utility','auc10','brier','mae50','iscore','rho')])
    # Supplementary low-Q MAE, identified using development labels only.
    low=q<1.
    print('low',low.sum())
    for k in ('law','atom','single','fusion','fusion-lite','fusion+atom'):
        z=pool(sets[k])
        m=quantile(z['mass'],.5)
        print(k,'low MAE',round(float(abs(q-m)[low].mean()),5),'rho',round(rank(q,z['q']),5))
if __name__=='__main__':study()
