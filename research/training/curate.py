"""Create one accepted structure per key. Partition before feature extraction."""
import os,csv,hashlib,json,math,collections
from pathlib import Path
from .identity import characterize
from .assays import extract
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache'
RESULTS=ROOT/'results'
CH=ROOT/'raw/chembl'
def safe(s):
    try:return characterize(s)
    except (ValueError,RuntimeError,OverflowError) as e:return 'rdkit_'+str(e)[:60]

def assign(df,hist):
    fit=hist.panel.isin(['aq_fit','epa_learn'])
    seen=set(hist[fit].scaffold)
    protect=set(hist[~fit].scaffold)-seen
    protect.update(set(df[df.part.isin(['recent','az','water'])].scaffold)-seen)
    def group(s):
        if s.part!='earlier':return s.part
        if s.scaffold in protect:return 'protected_scaffold'
        component=s.scaffold if s.scaffold not in seen else s.key
        u=int(hashlib.sha256(('sol12/26dec/'+component).encode()).hexdigest()[:12],16)/16**12
        if u<.12:return 'dev'
        return 'cal' if u<.24 else 'train'
    df['old_scaffold']=df.scaffold.isin(seen)
    df['part']=[group(s) for s in df.itertuples()]
    return df
def main():
    from .base import old_df,dump,load,sha256
    import numpy as np,pandas as pd
    assert not (RESULTS/'split.lock.json').exists()
    log=load(CH/'manifest.json')
    assert log['version']['chembl_db_version']=='ChEMBL_37'
    for name,h in log['hashes'].items():assert sha256(CH/name)==h
    extract()
    keys=set((CACHE/'legacy_keys.txt').read_text(encoding='utf8').splitlines())
    hist=old_df()
    ta=set(hist.taut)
    water=pd.read_csv(CACHE/'water.csv',keep_default_na=False)
    keys.update(water.key)
    ta.update(water.taut)
    df=pd.read_csv(CACHE/'accepted.csv',keep_default_na=False)
    assert df.activity.is_unique
    strings=sorted(df.input_smiles.unique())
    print('checking new chemical identities',len(strings),flush=True)
    lookup={}
    with ProcessPoolExecutor(int(os.environ.get('MOLASTRIA_WORKERS',3))) as pool:
        for i,a in enumerate(pool.map(safe,strings,chunksize=12)):
            lookup[strings[i]]=a
            if (i+1)%2000==0:print('normalized',i+1,flush=True)
    count=collections.Counter()
    valid=[]
    status={}
    for r in df.itertuples():
        meta=lookup[r.input_smiles]
        if isinstance(meta,str):why=meta
        else:
            s,k,g,t,mw=meta
            y=np.log10(r.value*1.e-9 if r.unit=='nM' else r.value*.001/mw)
            if k in keys:why='previous_key'
            elif t in ta:why='previous_tautomer'
            elif y>math.log10(1500/mw) or not np.isfinite(y):why='implausible_concentration'
            else:
                valid.append(dict(smiles=s,key=k,taut=t,scaffold=g,mw=mw,logS=y,activity=r.activity,doc=r.doc,year=r.year,
                          assay=r.assay,molecule=r.molecule,channel=r.channel,quality=r.quality,ph=str(r.ph)))
                why='eligible'
        count[why]+=1
        status[r.activity]=why
    df['screen']=df.activity.map(status)
    df.to_csv(CACHE/'screened.csv',index=False)
    df=pd.DataFrame(valid)
    print('filtered rows',len(df),count,flush=True)
    ambiguous=df.groupby('key').smiles.nunique()
    df=df[~df.key.isin(ambiguous[ambiguous>1].index)].copy()
    count['ambiguous_structures']=int((ambiguous>1).sum())
    equiv=df.groupby('taut').key.nunique()
    df=df[~df.taut.isin(equiv[equiv>1].index)].copy()
    count['ambiguous_tautomer_families']=int((equiv>1).sum())
    # One period only. If an eligible molecule appeared before the temporal split,
    # ignore any later value. AZ is always isolated as a whole assay.
    priority=np.where(df.channel=='AZ_buffer',0,np.where(df.year<2023,1,2))
    df['priority']=priority
    df=df[df.priority==df.groupby('key').priority.transform('min')].copy()
    # Keep a single measurement environment per structure. Prefer explicit water.
    df['aqueous_priority']=np.where(df.channel=='aqueous',0,1)
    df=df[df.aqueous_priority==df.groupby('key').aqueous_priority.transform('min')].copy()
    df['ph_dist']=df.ph.map(lambda a:abs(float(a)-7.0) if a else 2.)
    df=df.sort_values(['key','ph_dist','quality','activity'],ascending=[True,True,False,True])
    df=df[df.ph==df.groupby('key').ph.transform('first')].copy()
    rows=[]
    for k,q in df.groupby('key',sort=True):
        z=q.iloc[0]
        part=['az','earlier','recent'][int(z.priority)]
        quality=float(np.median(q.quality))
        if part=='earlier' and np.ptp(q.logS.to_numpy())>1:quality*=.4
        rows.append(dict(source='ChEMBL 37',smiles=z.smiles,key=k,taut=z.taut,scaffold=z.scaffold,mw=z.mw,
              logS=q.logS.median(),year=int(q.year.min()),assays='|'.join(sorted(q.assay.unique())),
              docs='|'.join(sorted(q.doc.unique())),quality=quality,lines='|'.join(map(str,q.activity)),
              temperature='',channel=z.channel,part=part,ph=z.ph,molecule=z.molecule))
    z=pd.concat([pd.DataFrame(rows),water],ignore_index=True)
    z=assign(z,hist)
    assert z.key.is_unique and z.taut.is_unique
    assert set(hist.key).isdisjoint(z.key) and set(hist.taut).isdisjoint(z.taut)
    summary=z.groupby(['part','channel']).size().to_string()
    print(summary,flush=True)
    z[z.part=='protected_scaffold'].drop(columns='logS').to_csv(RESULTS/'protected.csv',index=False)
    z=z[z.part!='protected_scaffold'].reset_index(drop=True)
    z['id']=np.arange(len(z))
    assert z.loc[z.part=='train','year'].max()<=2022 and z.loc[z.part=='recent','year'].min()>=2023
    tr=set(z.loc[z.part=='train','scaffold'])
    for part,d in z.groupby('part'):
        if part!='train':assert tr.isdisjoint(d[~d.old_scaffold].scaffold)
        d[['id','logS']].to_csv(CACHE/(part+'_labels.csv'),index=False)
    z.drop(columns=['logS']).to_csv(RESULTS/'planned.csv',index=False)
    dump(RESULTS/'curation.json',dict(steps=dict(count),chembl_version=log['version'],panels=summary,plan=sha256(RESULTS/'planned.csv')))
if __name__=='__main__':main()
