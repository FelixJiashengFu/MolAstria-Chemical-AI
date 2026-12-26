"""Train an independent optional lab-input model. Preserve the graph-only model."""
from evaluate import *
from molsol.assisted import inputs,gse,lab_fit,VIEWS
from molsol.adaptive import paired_transfer
from catboost import CatBoostRegressor
from support import difference
def meta_table():
    return pd.read_csv(BASE/'raw/SolCbio3Database_v1.csv',usecols=['id','smiles','mp','logPN']).set_index('id')
def props(df,benchmark=False):
    mp=[];lp=[]
    source=meta_table()
    if benchmark:lines=tab(OLD/'raw/v10/split.csv').set_index('id')
    look=tab(C/'extra.csv')
    lookup=look[look.source=='SolCbio3'].set_index('rid')
    for r in df.itertuples():
        if benchmark:
            entry=lines.loc[int(r.ref)]
            assert entry.key==r.key and entry.source=='cbio'
            ids=[source.index[int(i)-2] for i in str(entry.lines).split('|')]
        else:ids=r.ref.split('|')
        d=source.loc[ids]
        assert all(lookup.loc[i,'key']==r.key for i in ids)
        mp.append(np.median(d.mp));lp.append(np.median(d.logPN))
    return np.array(mp),np.array(lp)
def extra_graph(df,net):
    v=raw_results(df,net,ends=('auto','intrinsic'),calibrated=True)
    r=v['intrinsic']
    x,=arrays(df,('desc',))
    pred=paired_transfer(x,v['auto']['pred'],r['pred'],r['scale'],load(DEST/'support.json'))[0]
    return np.column_stack([r['pred'],pred])
def select():
    check('support');check('decisions');check()
    assert not (OUT/'physical-decision.lock.json').exists()
    study={}
    def table(which):
        lane_df=lane(which)
        z=lane_df[(lane_df.task=='intrinsic')&(lane_df.source=='SolCbio3')]
        mp,lp=props(z)
        x,=arrays(z,('desc',))
        a=inputs(x,mp,lp)
        assert np.isfinite(a).all()
        return z,a,mp,lp
    fit,a,mp,lp=table('fit')
    dev,b,bmp,blp=table('dev')
    m=a.mean(0);sd=a.std(0).clip(.01)
    def norm(z):return np.column_stack([np.ones(len(z)),((z-m)/sd).clip(-4,4)])
    target=fit.y.to_numpy()-gse(mp,lp)
    y=dev.y.to_numpy()
    base=gse(bmp,blp)
    yv=y-base
    ridge=[]
    for lam in [3.,15.,75.,300.,1200.]:
        beta=difference(norm(a),target,lam)
        err=measure(yv,norm(b)@beta)
        ridge.append(dict(ridge=lam,**err))
    best=min(ridge,key=lambda item:item['mae']+.18*item['rmse'])
    beta=difference(norm(a),target,best['ridge'])
    tree=CatBoostRegressor(loss_function='Huber:delta=0.6',eval_metric='MAE',depth=5,thread_count=4,
        iterations=1400,learning_rate=.04,l2_leaf_reg=5,border_count=64,random_seed=1331,
        od_type='Iter',od_wait=180,use_best_model=True,allow_writing_files=False,verbose=False)
    tree.fit(a,target,eval_set=(b,yv))
    tree.save_model(str(DEST/'assisted.cbm'))
    model=Ensemble(DEST,load(DEST/'model.json'),resolve_device('auto')[0])
    graph=extra_graph(dev,model)
    z=np.column_stack([base,base+norm(b)@beta,base+tree.predict(b),graph])
    # Guide a low-capacity blend toward stability on a small development lane.
    prior=np.array([.13,.15,.22,.25,.25])
    def loss(w):
        e=y-z@w
        return np.sqrt(e*e+.001).mean()+.15*np.sqrt((e**2).mean())+.055*np.sum((w-prior)**2)
    opt=minimize(loss,prior,method='SLSQP',bounds=[(0.,1.)]*len(prior),
                 constraints=dict(type='eq',fun=lambda w:sum(w)-1.),options={'ftol':1e-11})
    assert opt.success and abs(sum(opt.x)-1.)<1e-8
    state=dict(mean=m.tolist(),sd=sd.tolist(),beta=beta.tolist(),weights=opt.x.tolist(),
        views=VIEWS,tree=sha256(DEST/'assisted.cbm'),parent=sha256(DEST/'support.json'),
        n_fit=len(fit),n_dev=len(dev),ranges=dict(mp=[mp.min(),mp.max()],logp=[lp.min(),lp.max()]))
    metrics={k:measure(y,v) for k,v in zip(VIEWS,z.T)}
    metrics['assisted']=measure(y,z@opt.x)
    print('dev',metrics,'weights',opt.x,flush=True)
    dump(OUT/'physical-dev.json',dict(ridge=ridge,selected=best,trees=tree.tree_count_,metrics=metrics,parameters=state))
    seal('physical-decision',[BASE/'physical.md',BASE/'physical.py',APP/'molsol/assisted.py',
                             OUT/'physical-dev.json',DEST/'assisted.cbm',OUT/'support.lock.json'])
    cal,c,_,_=table('cal')
    cg=extra_graph(cal,model)
    mu,scale,_=lab_fit(c,cg,tree,state)
    state['calibration']=grouped_quantile(abs(mu-cal.y.values)/scale,cal.scaffold.values)
    dump(DEST/'assisted.json',state)
    print('calibration',state['calibration'])
    seal('physical',[OUT/'physical-decision.lock.json',DEST/'assisted.json'])

def evaluate():
    check('physical-decision');check('physical');check('support');check()
    z=tab(OUT/'final-paired.csv')
    d=z[z.panel=='aq_cbio'].copy()
    x,=arrays(d,('desc',))
    mp,lp=props(d,benchmark=True)
    a=inputs(x,mp,lp)
    tree=CatBoostRegressor().load_model(str(DEST/'assisted.cbm'))
    state=load(DEST/'assisted.json')
    mu,scale,parts=lab_fit(a,d[['initial13','v13']].values,tree,state)
    h=scale*state['calibration']['selected']
    y=d.y.values
    assert len(y)==874 and np.isfinite(mu).all()
    report={k:measure(y,p) for k,p in zip(VIEWS,parts.T)}
    report['v12']=measure(y,d.v12.values)
    report['assisted']=statistics(y,mu,h)
    for k,p in [('v12',d.v12.values),('direct',parts[:,3]),('paired',parts[:,4]),('gse',parts[:,0])]:
        report['delta_vs_'+k]=bootstrap(abs(mu-y)-abs(p-y),d.scaffold)
    report['low6']=statistics(y[y<=-6],mu[y<=-6],h[y<=-6])
    print(report)
    df=d[['idx','key','ref','scaffold','smiles','y','v12','initial13','v13']].copy()
    df['mp_C']=mp;df['neutral_logP']=lp;df['gse']=parts[:,0];df['assisted']=mu;df['assisted_half']=h
    df.to_csv(OUT/'lab-assisted.csv',index=False)
    dump(OUT/'physical-report.json',report)
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):{'train':select,'evaluate':evaluate}[sys.argv[1]]()
