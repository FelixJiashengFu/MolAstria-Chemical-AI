"""Frozen identities and endpoints for a graph-only branch, independent of 1.2 predictions."""
from scan import BASE,OLD,APP,read,history,assays
from molsol.common import load,dump,sha256
import pandas as pd,numpy as np,math,hashlib,collections,sys,re
C=BASE/'cache'
OUT=BASE/'results'
LOCS={'aq':OLD/'raw/v10','epa':OLD/'raw/v11','chem':OLD/'cache/new'}
TEST=('epa_test','recent','az','water','aq_test','aq_ochem','aq_bigsol','aq_cbio')
DEV=('epa_dev','dev')
CAL=('aq_cal','epa_cal','cal')
def tab(path):return pd.read_csv(path,keep_default_na=False)
def hsplit(x):
    return int(hashlib.sha256(('ma13-v1/'+x).encode()).hexdigest()[:12],16)/16**12
def outside(a,b):
    return ~a.key.isin(b.key) & ~a.taut.isin(b.taut)
def no_overlap(*groups):
    for j,d in enumerate(groups):
        for e in groups[:j]:
            for col in ('key','taut'):
                assert not set(d[col])&set(e[col]),(d.panel.unique(),col,len(set(d[col])&set(e[col])))
def single(df):
    # Reject multiple stereostructures per connectivity and cross-key families.
    z=df[df.groupby('key').smiles.transform('nunique')==1].copy()
    return z[z.groupby('taut').key.transform('nunique')==1].copy()
def cols(df):return df[['smiles','key','taut','scaffold','mw']].copy()
def common(d,panel,task,ref,source,y,partition,relation='=',w=1.0):
    x=cols(d)
    for name,values in dict(panel=panel,task=task,ref=ref,source=source,y=y,split=partition,rel=relation,weight=w).items():
        x[name]=values
    for f in ('docs','channel','ph','year','assays'):
        x[f]=d[f] if f in d else ''
    return x.reset_index(drop=True)
def merge(rows):return pd.concat(rows,ignore_index=True)
def protocol_check(r):
    if r.kind=='aqueous':return True
    # An endpoint name by itself does not establish that water was the medium.
    q=r.desc.lower()
    return bool(assays.WATER.search(q) or str(r.ph) or 'pbs' in q or 'phosphate buffered saline' in q)
def prepare():
    if (OUT/'split.lock.json').exists():raise FileExistsError('Use an empty working copy.')
    a=tab(OLD/'results/history.csv')
    b=tab(OLD/'results/split.csv')
    a['feature']=a.base+':'+a.id.astype(str)
    b['feature']='chem:'+b.id.astype(str)
    assert len(b[b.usable])==len(b)-21
    fit=a[a.panel.isin(['aq_fit','epa_learn'])].copy()
    old_seen=set(fit.scaffold)|set(b.loc[(b.part=='train')&b.usable,'scaffold'])
    protect=a[~a.panel.isin(['aq_fit','epa_learn'])]
    old_overlap=fit[~outside(fit,protect)]
    fit=fit[outside(fit,protect)].drop_duplicates('taut').copy()
    print('Legacy fit removals',len(old_overlap),'overlap rows,',6096-len(fit),'total')
    refs={r['key']:r['lines'] for f in ('artifacts/training_index.csv','tuned/additions.csv') for r in read(OLD/'.models'/f)}
    rows=[common(fit,fit.panel,'water',fit.key.map(refs),np.where(fit.base=='aq','AqSolDBc','EPA S1'),fit.train_y.astype(float),'fit',w=np.where(fit.unit_flag,.08,1.0))]
    assert rows[0].ref.notna().all()
    for panel in ['epa_dev','epa_cal','aq_cal',*TEST]:
        u=a[a.panel==panel]
        if not len(u):continue
        if panel.startswith('epa_') and panel!='epa_test':
            y=np.load(OLD/'raw/v11'/(panel[4:]+'_y.npy'))
        elif panel=='aq_cal':
            labels=tab(OLD/'raw/v10/cal_targets.csv')
            assert np.array_equal(labels.id,u.id)
            y=labels.logS.values
        else:y=np.nan
        part='test' if panel in TEST else ('dev' if panel in DEV else 'cal')
        rows.append(common(u,panel,'intrinsic' if panel=='aq_cbio' else 'water',u.id,panel,y,part))
    for part,g in b[b.usable].groupby('part'):
        lane={'train':'fit','dev':'dev','cal':'cal'}.get(part,'test')
        y=tab(OLD/'cache'/f'{part}_labels.csv').set_index('id').loc[g.id,'logS'].values if lane!='test' else np.nan
        task=np.where(g.channel.isin(['buffer_or_pH','AZ_buffer']),'buffer',np.where(g.channel=='pure_water','water','solution'))
        rows.append(common(g,part,task,g.lines if lane=='fit' else g.id,g.source,y,lane,w=np.clip(pd.to_numeric(g.quality,errors='coerce').fillna(1.).values,.2,1.)))
    prior=merge(rows)
    tests=prior[prior.split=='test']
    cal=prior[(prior.split=='cal') & outside(prior,tests)].drop_duplicates('taut')
    dev=prior[(prior.split=='dev') & outside(prior,merge([tests,cal]))].drop_duplicates('taut')
    train=prior[prior.split=='fit']
    no_overlap(train,dev,cal,tests)
    print('Retained',list(map(len,[train,dev,cal,tests])))
    e=tab(C/'extra.csv')
    e['docs']=e.doc
    e['assays']=e.assid
    e['value']=pd.to_numeric(e.value)
    with np.errstate(invalid='ignore',divide='ignore'):
        e['logS']=np.where(e.unit=='logM',e.value,np.log10(e.value)-np.where(e.unit=='nM',9,3+np.log10(e.mw)))
    assert e.unit.isin(['nM','logM','ug.mL-1']).all()
    e=e[np.isfinite(e.logS)&(e.logS<=np.log10(1500/e.mw))].copy()
    # Only the exact same canonical stereostructure is allowed for a paired label.
    z=e[e.source.isin(['SolCbio3','Lovric'])].copy()
    z=z[z.smiles.isin(set(train.smiles)|set(cal[cal.panel=='aq_cal'].smiles))]
    z=single(z)
    z=z.sort_values(['key','source','rid'],ascending=[True,False,True])
    # Choose SolCbio3 if both compilations report the same graph. Median within source.
    z=z[z.source==z.groupby('key').source.transform('first')].copy()
    z['y']=z.groupby('key').logS.transform('median')
    z['ref']=z.groupby('key').rid.transform(lambda x:'|'.join(map(str,x)))
    z=z.drop_duplicates('key')
    z['split']=np.where(z.smiles.isin(cal.smiles),'cal',np.where(z.taut.map(hsplit)<.15,'dev','fit'))
    s=common(z,'s0_'+z.split,'intrinsic',z.ref,z.source,z.y,z.split)
    s['docs']=''
    train=train[outside(train,s[s.split!='fit'])]
    print('Paired S0 labels',s.groupby(['split','source']).size().to_dict())
    z=e[(e.source=='ChEMBL 37')&e.route.isin(['new','reserved_scaffold'])].copy()
    z=z[[protocol_check(r) for r in z.itertuples()]].copy()
    z=single(z)
    z['rel']=z.rel.str[0]
    z['ph_dist']=np.abs(pd.to_numeric(z.ph,errors='coerce')-7.).fillna(2.)
    z['task']=np.where(z.kind!='aqueous',z.kind,np.where(z.channel=='buffer_or_pH','buffer','solution'))
    archive=merge([cols(a),cols(b),cols(tab(OLD/'results/protected.csv'))])
    z=z[outside(z,archive)].copy()
    bio=tab(C/'biogen.csv')
    bio=bio[outside(bio,archive)].copy()
    bio=single(bio[bio.route.isin(['new','reserved_scaffold'])]).drop_duplicates('key')
    bio['ph']='6.8'
    bio['channel']='buffer_or_pH'
    fresh=[common(bio,'biogen','buffer',bio.rid,'Biogen',bio.y,'test')]
    z=z[outside(z,bio)]
    si=z[(z.kind=='intrinsic')&(z.rel=='=')].copy()
    si=si.sort_values(['key','ph_dist','rid'])
    si=si[si.ph==si.groupby('key').ph.transform('first')].copy()
    si['y']=si.groupby('key').logS.transform('median')
    si['ref']=si.groupby('key').rid.transform(lambda x:'|'.join(map(str,x)))
    si=si.drop_duplicates('key')
    fresh.append(common(si,'chembl_s0','intrinsic',si.ref,si.source,si.y,'test'))
    z=z[(z.kind!='intrinsic')&outside(z,si)].copy()
    # Never train on a later report of an earlier compound.
    z=z[(z.year<2023)==(z.groupby('key').year.transform('min')<2023)].copy()
    z['exact']=z.rel=='='
    z=z.sort_values(['key','exact','ph_dist','quality','rid'],ascending=[True,False,True,False,True])
    z=z[(z.ph==z.groupby('key').ph.transform('first')) & (z.task==z.groupby('key').task.transform('first'))].copy()
    z=z[z.rel==z.groupby('key').rel.transform('first')].copy()
    z['y']=z.groupby('key').logS.transform('median')
    z['ref']=z.groupby('key').rid.transform(lambda x:'|'.join(map(str,x)))
    z=z.drop_duplicates('key')
    later=z[z.year>=2023]
    fresh.append(common(later,np.where(later.exact,'kin_recent','bound_recent'),later.task,later.ref,later.source,later.y,'test',later.rel))
    fresh=merge(fresh)
    assert fresh.key.is_unique and fresh.taut.is_unique
    tests=merge([tests,fresh])
    blocked=set(tests.scaffold)-old_seen
    earlier=z[(z.year<2023)&(z.route=='new')&~z.scaffold.isin(blocked)].copy()
    reserved_docs=set('|'.join(map(str,tests.docs)).split('|'))
    earlier=earlier[~earlier.docs.isin(reserved_docs)].copy()
    earlier['u']=[hsplit(r.key if r.scaffold in old_seen else r.scaffold) for r in earlier.itertuples()]
    earlier['split']=np.where(earlier.u<.14,'dev',np.where(earlier.u<.28,'cal','fit'))
    earlier=earlier[earlier.exact | (earlier.split=='fit')].copy()
    extra=common(earlier,np.where(earlier.exact,'kin_','bound_')+earlier.split,earlier.task,earlier.ref,earlier.source,earlier.y,earlier.split,earlier.rel,np.where(earlier.exact,earlier.quality,.5))
    allrows=merge([train,dev,cal,tests,s,extra])
    allrows['idx']=np.arange(len(allrows))
    ix={r.smiles:r.feature for r in a.itertuples()}
    ix.update({r.smiles:r.feature for r in b[b.usable].itertuples()})
    xx=np.load(C/'extra2d.npz')['smiles'].tolist()
    ix.update({s:'extra:'+str(i) for i,s in enumerate(xx)})
    allrows['feature']=allrows.smiles.map(ix)
    if allrows.feature.isna().any():raise RuntimeError(str(allrows[allrows.feature.isna()].groupby('panel').size()))
    train,dev,cal,tests=[allrows[allrows.split==x] for x in ('fit','dev','cal','test')]
    no_overlap(train,dev,cal,tests)
    assert set(train.scaffold).isdisjoint(blocked)
    assert train.groupby(['key','task']).size().max()==1
    assert not ((train.rel!='=') & (train.panel!='bound_fit')).any()
    allrows['novel']=~allrows.scaffold.isin(set(train.scaffold))
    paths=[]
    for lane in ('fit','dev','cal','test'):
        d=allrows[allrows.split==lane]
        if lane=='test':d=d[~d.panel.isin(TEST)]
        assert np.isfinite(d.y).all()
        fn=C/(lane+'_labels.csv')
        d[['idx','y']].to_csv(fn,index=False)
        paths.append(fn)
    index=allrows.drop(columns=['y'])
    index.to_csv(OUT/'partitions.csv',index=False)
    paths.append(OUT/'partitions.csv')
    counts=index.groupby(['split','panel','task','rel']).size().to_string()
    print(counts,flush=True)
    paths.extend([BASE/'scan.py',BASE/'biogen.py',BASE/'feature_extra.py',BASE/'partition.py',BASE/'protocol.md',C/'extra2d.npz',C/'extra_graph.npy',C/'biogen.csv',C/'extra.csv',*sorted((BASE/'raw').glob('*.csv')),OLD/'results/history.csv',OLD/'results/split.csv',OLD/'results/paired.csv',OLD/'raw/chembl/manifest.json'])
    paths.extend(d/f'{n}.npy' for d in LOCS.values() for n in ['desc','bits','graph'])
    h={Path(p).relative_to(BASE.parent).as_posix():sha256(p) for p in paths}
    dump(OUT/'split.lock.json',dict(hashes=h,fit_keys=train.key.nunique(),fit_examples=len(train),previous_tautomer_overlaps=old_overlap.taut.nunique(),counts=counts,overlap_by_key=0,overlap_by_tautomer=0))
if __name__=='__main__':
    from pathlib import Path
    prepare()
