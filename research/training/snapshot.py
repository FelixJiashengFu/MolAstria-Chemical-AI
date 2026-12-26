"""Reconcile 1.0, 1.1 and the published checkpoint. Does not score test labels."""
from .base import *
from .identity import history_identity
from concurrent.futures import ProcessPoolExecutor
def collect():
    outer=Path(os.environ['MOLASTRIA_HISTORY'])
    for source,folder,lockname in [('molastria-sol',AQ,'locked'),('molastria-sol-1.1-training',EPA,'continuation_lock')]:
        src=outer/source
        folder.mkdir(exist_ok=True,parents=True)
        lock=load(src/'results'/(lockname+'.json'))
        for p,h in lock.items():
            if sha256(src/p)!=h:raise ValueError(p)
        for nm in ['graph','geometry','descriptors']:
            assert load(src/'results'/f'{nm}.json')['split']==lock['results/split.csv']
        files=['results/split.csv','results/'+lockname+'.json','results/graph.json','results/geometry.json','results/descriptors.json',
               *['cache/'+f+'.npy' for f in ['desc','bits','graph','monroe']]]
        if folder==AQ:
            files.extend('cache/'+k+'_targets.csv' for k in ('fit','cal','test','ochem','cbio','bigsol'))
            files.extend(['raw/aqsoldbc.csv','raw/ochem.csv'])
        else:
            files+=['cache/forecast.npz','cache/learn_y.npy','cache/dev_y.npy','cache/cal_y.npy','cache/test_y.npy']
        for f in files:
            dst=folder/Path(f).name
            if not dst.is_file():shutil.copyfile(src/f,dst)
            assert sha256(dst)==sha256(src/f)
def main():
    h=check_parent()
    print('Public snapshot verified:',len(h),flush=True)
    if not (RAW/'parents.lock.json').exists():
        collect()
        dump(RAW/'parents.lock.json',{p.relative_to(ROOT).as_posix():sha256(p) for root in [AQ,EPA] for p in root.iterdir() if p.is_file()})
    for f,k in load(RAW/'parents.lock.json').items():assert sha256(ROOT/f)==k
    orig=pd.read_csv(AQ/'split.csv')
    ep=pd.read_csv(EPA/'split.csv')
    v=np.isfinite(xy(EPA)[3]).all(1)
    assert np.flatnonzero(~v).tolist()==[448] and ep.loc[448,'part']=='learn'
    ep.loc[~v,'part']='no3d'
    frames=[]
    for df,tag in [(orig,'aq'),(ep,'epa')]:
        assert np.array_equal(np.arange(len(df)),df.id)
        d=df[['id','smiles','key','scaffold']].copy()
        d['base']=tag
        d['panel']=tag+'_'+df.part
        frames.append(d)
    d=pd.concat(frames,ignore_index=True)
    print('Validating structures:',len(d),flush=True)
    with ProcessPoolExecutor(8) as pool:
        records=list(pool.map(history_identity,d.smiles,chunksize=16))
    smiles,keys,sc,taut,mw=map(np.array,zip(*records))
    for a,b in [(d.smiles,smiles),(d.key,keys),(d.scaffold,sc)]:assert np.array_equal(a,b)
    d['taut']=taut
    d['mw']=mw
    fit=d.panel.isin(['aq_fit','epa_learn'])
    d['train_y']=np.nan
    ref=pd.concat([pd.read_csv(ART/'training_index.csv'),pd.read_csv(TUNED/'additions.csv')],ignore_index=True)
    assert np.array_equal(ref.smiles,d.loc[fit,'smiles']) and np.array_equal(ref.key,d.loc[fit,'key'])
    train_y=np.r_[pd.read_csv(AQ/'fit_targets.csv').logS,np.load(EPA/'learn_y.npy')[v[ep.part.isin(['learn','no3d'])]]]
    np.testing.assert_allclose(ref.logS,train_y,atol=1e-12)
    d.loc[fit,'train_y']=train_y
    d['unit_flag']=fit & (d.train_y>np.log10(1500/d.mw))
    d['taut_match']=d.taut.isin(set(d.loc[fit,'taut'])) & ~fit
    d['key_match']=d.key.isin(set(d.loc[fit,'key'])) & ~fit
    d['novel']=~d.scaffold.isin(set(d.loc[fit,'scaffold']))
    assert not d.key_match.any()
    audit={name:dict(n=len(g),novel=int(g.novel.sum()),keys=g.key.nunique(),unit_flags_train=int(g.unit_flag.sum()),
                   taut_match=int(g.taut_match.sum()),key_match=int(g.key_match.sum())) for name,g in d.groupby('panel')}
    assert audit['epa_test']['n']==605 and audit['epa_test']['novel']==250 and audit['epa_dev']['n']==260
    print('Identity recheck:',audit,flush=True)
    d.to_csv(RESULTS/'history.csv',index=False)
    df,x,y=replay()
    ref0=dict(np.load(ART/'references.npz'))
    app=dict(np.load(TUNED/'spatial_append.npz'))
    for u,z in zip(x,[np.vstack((ref0['x'],app['extra_x'])),np.unpackbits(np.vstack((ref0['b'],app['extra_b'])),axis=1),
                      np.vstack((ref0['h'],x[2][4923:])),np.vstack((np.load(ART/'spatial.npz')['h3'],app['extra_h']))]):
        np.testing.assert_array_equal(u,z)
    labelbank=np.r_[np.load(ART/'tab3d.npz')['ty'],np.load(TUNED/'context_extension.npz')['y']]
    np.testing.assert_allclose(labelbank,y,atol=2e-6)
    print('Replayed observations confirmed',len(y))
    dump(RESULTS/'parent_audit.json',dict(checksums=h,observations=len(y),sets=audit,environment=get_stats()))
if __name__=='__main__':main()
