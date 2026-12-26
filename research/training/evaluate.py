"""Independent, paired evaluation of the frozen 1.2 and the original 1.1 on the same rows."""
from .base import *
from .panels import TEST,truth,get_set,frozen
import hashlib
from threadpoolctl import threadpool_limits
REPS=10000

def grouped(diff,group):
    group=np.asarray(group)
    _,idx,n=np.unique(group,return_inverse=True,return_counts=True)
    means=np.bincount(idx,weights=np.asarray(diff))
    if len(n)<2:return dict(groups=len(n),lo=None,hi=None)
    rng=np.random.default_rng(20261226)
    all_values=[]
    for i in range(0,REPS,200):
        pick=rng.integers(len(n),size=(min(200,REPS-i),len(n)),dtype=np.int32)
        all_values.append(means[pick].sum(1)/n[pick].sum(1))
    tail=np.quantile(np.concatenate(all_values),[.025,.975])
    return dict(groups=len(n),lo=tail[0],hi=tail[1],macro_change=np.mean(means/n))

def document_groups(rows):
    # Collapse documents sharing any aggregated test structure before resampling.
    rep={}
    def get(k):
        while rep[k]!=k:
            rep[k]=rep[rep[k]];k=rep[k]
        return k
    for x in rows:
        docs=x.split('|')
        for k in docs:rep.setdefault(k,k)
        for k in docs:rep[get(k)]=get(docs[0])
    return np.array([get(d.split('|')[0]) for d in rows])
def compare(frame,by_doc=False):
    yt=frame.y.to_numpy()
    p0,p1=[frame[k].to_numpy() for k in ('v11','v12')]
    d=abs(p1-yt)-abs(p0-yt)
    a=scores(yt,p0,frame.half11.to_numpy())
    b=scores(yt,p1,frame.half12.to_numpy())
    summary=dict(n=len(yt),v11=a,v12=b,change=d.mean(),relative_drop=-d.mean()/a['mae'],better=int((d<0).sum()),
              worse=int((d>0).sum()),ties=int((d==0).sum()),scaffold_ci=grouped(d,frame.scaffold))
    if by_doc:summary['document_ci']=grouped(d,document_groups(frame.docs))
    return summary
def infer():
    from molsol.predict import Predictor
    from enhanced.engine import State
    import torch
    gate_lock('model.lock');gate_lock('decision.lock');gate_lock('split.lock')
    check_parent()
    host=Predictor(continuation='1.2')
    digest=sha256(RESULTS/'model.lock.json')
    for k in TEST:
        df,x=get_set(k)
        out=CACHE/f'new_{k}.npz'
        proof=out.with_suffix('.json')
        fn=CACHE/f'old_{k}.npz'
        prior=load(fn.with_suffix('.json'))
        assert prior['keys_hash']==hashlib.sha256('\n'.join(df.key).encode()).hexdigest()
        assert prior['output']==sha256(fn)
        assert prior['parent']==sha256(ROOT/'model-files.json') and prior['split']==sha256(RESULTS/'split.lock.json')
        assert not set(df.key)&host.ext.keys
        tag=dict(locked=digest,old=prior['output'],key=prior['keys_hash'])
        if out.exists() and proof.exists() and load(proof)==dict(**tag,sha=sha256(out)):continue
        old=frozen(k)
        pred=[]
        batch=1024
        for i in range(0,len(df),batch):
            sl=slice(i,i+batch)
            r=host.ext.evaluate_with_info(*take(x,sl),previous=old['values'][sl])
            mu3,sig3,rad3=host.ext.measure(x[0][sl],r['values'][:,:3],r['gate'],r['extended'][:,:3],
                                        r['anchor'][:,:3],r['similarity'],r['source_margin'])
            r.update(compact=mu3,compact_half=rad3)
            pred.append(r)
            print('1.2',k,min(i+batch,len(df)),len(df),'rows',flush=True)
        data={key:np.concatenate([q[key] for q in pred]) for key in pred[0]}
        assert np.allclose(data['old']@W,old['mu']) and all(np.isfinite(t).all() for t in data.values())
        np.savez(out,**data)
        dump(proof,dict(**tag,sha=sha256(out)))
        if torch.cuda.is_available():torch.cuda.empty_cache()

def evaluate():
    gate_lock('model.lock');gate_lock('decision.lock');split=gate_lock('split.lock')
    ext=pd.read_csv(OUT/'records.csv')
    old=old_df()
    train=old[old.panel.isin(['aq_fit','epa_learn'])]
    scopes=set(train.scaffold)|set(ext.scaffold)
    trkey=set(train.key)|set(ext.key)
    znew=pd.read_csv(RESULTS/'split.csv',keep_default_na=False)
    trtaut=set(train.taut)|set(znew[znew.usable&(znew.part=='train')].taut)
    summary={};out=[];ablation={}
    print('Paired tests: 1.1 → 1.2',flush=True)
    for k in TEST:
        df,x=get_set(k);del x
        y=truth(k)
        v=frozen(k)
        file=CACHE/f'new_{k}.npz'
        proof=load(file.with_suffix('.json'))
        assert proof['locked']==sha256(RESULTS/'model.lock.json') and proof['sha']==sha256(file)
        assert proof['old']==sha256(CACHE/f'old_{k}.npz')
        assert proof['key']==hashlib.sha256('\n'.join(df.key).encode()).hexdigest()
        z=dict(np.load(file))
        assert set(df.key).isdisjoint(trkey)
        frame=df[['id','key','smiles','scaffold','mw']].copy()
        frame['panel']=k
        for fld in ('docs','channel','source','year','ph','assays','lines','temperature'):
            frame[fld]=df[fld] if fld in df else ''
        if k.startswith(('aq_','epa_')):
            previous=pd.read_csv((EPA if k=='epa_test' else AQ)/'split.csv',keep_default_na=False)
            refs=previous.set_index('id').loc[df.id].reset_index()
            assert np.array_equal(refs.key,df.key)
            frame['source']={'epa_test':'EPA S2','aq_test':'AqSolDBc','aq_ochem':'OChem',
                             'aq_cbio':'SolCbio3 v1','aq_bigsol':'BigSolDB 2.1'}[k]
            frame['lines']=refs['refs' if k=='epa_test' else 'lines'].astype(str)
        frame['novel']=~df.scaffold.isin(scopes)
        frame['taut_flag']=df.taut.isin(trtaut)
        frame['unit_flag']=y>np.log10(1500/df.mw.to_numpy())
        frame['y']=y
        frame['v11']=v['mu'];frame['half11']=v['half']
        frame['v12']=z['mu'];frame['half12']=z['half']
        frame['compact']=z['compact'];frame['compact_half']=z['compact_half']
        for rev in ('11','12'):
            frame['lower'+rev]=frame['v'+rev]-frame['half'+rev]
            frame['upper'+rev]=frame['v'+rev]+frame['half'+rev]
            frame['ae'+rev]=abs(frame['v'+rev]-y)
        frame['difference']=frame.ae12-frame.ae11
        frame['transfer_weight']=z['gate']
        frame['calibration_group']=np.where(z['source_margin']>=0,'transfer','legacy')
        frame['sim11']=v['similarity']
        frame['sim12']=z['similarity']
        if k in ['recent','az','water']:assert not frame.taut_flag.any()
        summary[k]=compare(frame,k in ['recent','water'])
        summary[k]['compact']=scores(y,z['compact'],z['compact_half'])
        s=summary[k]
        print(k,len(df),round(s['v11']['mae'],5),round(s['v12']['mae'],5),
              '95% CI',s['scaffold_ci'],'coverage',round(s['v12']['coverage'],4),flush=True)
        if k=='epa_test':
            assert len(df)==605 and frame.novel.sum()==250 and frame.taut_flag.sum()==7 and frame.unit_flag.sum()==3
            assert abs(s['v11']['mae']-.7649517)<.002
            for tag,mask in [('no_tautomers',~frame.taut_flag),('no_units',~frame.unit_flag),
                            ('sensitivity',~(frame.taut_flag|frame.unit_flag)),('seen',~frame.novel)]:
                summary[k+'_'+tag]=compare(frame[mask])
        if k in ['epa_test','recent','water','az']:
            summary[k+'_novel']=compare(frame[frame.novel],k=='recent')
            if k=='recent':
                for c,g in frame.groupby('channel'):summary[k+'_'+c]=compare(g,True)
                for year,g in frame.groupby('year'):summary[k+'_'+str(year)]=compare(g,True)
            main=z['values']
            ablation[k]={'original':scores(y,v['mu']),'updated':scores(y,z['mu']),
                         'no_transfer':scores(y,z['anchor']@W),'full_transfer':scores(y,z['extended']@W)}
            for j,name in enumerate(ENSEMBLE):
                modified=main.copy();modified[:,j]=v['values'][:,j]
                ablation[k]['restore_'+name]=scores(y,modified@W)
        for j,name in enumerate(ENSEMBLE):
            frame['v11_'+name]=v['values'][:,j]
            frame['v12_'+name]=z['values'][:,j]
        out.append(frame)
    report=pd.concat(out,ignore_index=True)
    report.to_csv(RESULTS/'paired.csv',index=False,encoding='utf-8-sig')
    dump(RESULTS/'paired.json',summary)
    pd.DataFrame([dict(panel=k,**summary[k]['compact']) for k in TEST]).to_csv(RESULTS/'compact.csv',index=False)
    dump(RESULTS/'ablation.json',ablation)
    pd.DataFrame([dict(panel=k,n=s['n'],mae_11=s['v11']['mae'],mae_12=s['v12']['mae'],delta=s['change'],
                  pct_reduction=100*s['relative_drop'],ci_lower=s['scaffold_ci']['lo'],ci_upper=s['scaffold_ci']['hi'],
                  rmse_11=s['v11']['rmse'],rmse_12=s['v12']['rmse'],R2_11=s['v11']['r2'],R2_12=s['v12']['r2'],
                  over2_11=s['v11']['over2'],over2_12=s['v12']['over2'],coverage_11=s['v11']['coverage'],
                  coverage_12=s['v12']['coverage'],width_11=s['v11']['width'],width_12=s['v12']['width']) for k,s in summary.items()]).to_csv(RESULTS/'metrics.csv',index=False)
    dump(RESULTS/'evaluation.json',dict(repetitions=REPS,seed=20261226,locked=sha256(RESULTS/'model.lock.json'),
            table_sha256=sha256(RESULTS/'paired.csv'),scores_sha256=sha256(RESULTS/'paired.json'),
            primary='recent',historical='epa_test',historical_novel='epa_test_novel',
            note='Legacy panels may overlap each other. No pooled average.',train_n=split['total_training']))
if __name__=='__main__':
    import sys
    with threadpool_limits(5):
        if 'infer' in sys.argv:infer()
        else:evaluate()
