"""Keep genuinely new pure-water records out of all tuning steps."""
from collections import Counter
from .base import *
from .identity import characterize
from rdkit import Chem,rdBase
def earlier():
    old=old_df()
    seen=set(old.key)
    for filename in ('aqsoldbc.csv','ochem.csv'):
        for s in pd.read_csv(AQ/filename).SMILES:
            with rdBase.BlockLogs():
                m=Chem.MolFromSmiles(s)
                if m:seen.add(Chem.MolToInchiKey(m).split('-')[0])
    return seen,set(old.taut)
def pure():
    out=[]
    stats={}
    for f,h in [('BigSolDBv2.2.csv','6b63f86601369f92530bedf6b93c3fb92a2731390b28a0aabf55ad005acba401'),
                ('MixtureSolDB.csv','be72940b1d9ba03eacf142cfb26e774b658617dbf8fefb3cfb96f27c4da5e51d')]:
        p=RAW/f
        assert sha256(p)==h
        count=Counter()
        for d in pd.read_csv(p,chunksize=12000,low_memory=False,float_precision='round_trip'):
            d['line']=d.index+2
            count['raw']+=len(d)
            if f.startswith('Big'):
                ok=(d.SMILES_Solvent=='O')&(d.Solvent=='water')
                field='BigSolDB 2.2'
            else:
                ok=d.IsPureSolventEndpoint & (((d.Solvent1=='water')&(d.SMILES_Solvent1=='O')&(d.Fraction_Solvent1==1)&(d.Fraction_Solvent2==0))|
                                               ((d.Solvent2=='water')&(d.SMILES_Solvent2=='O')&(d.Fraction_Solvent2==1)&(d.Fraction_Solvent1==0)))
                field='MixtureSolDB v3'
            count['pure_water']+=int(ok.sum())
            for r in d[ok & (abs(d.Temperature_K-298.15)<=5.0001)].to_dict(orient='records'):
                count['in_temp']+=1
                try:s,k,g,t,mw=characterize(r['SMILES_Solute'])
                except (ValueError,RuntimeError):
                    count['structure_skip']+=1
                    continue
                x=r['Solubility(mole_fraction)']
                if not 0<x<1:count['range_skip']+=1;continue
                if f.startswith('Big') and np.isfinite(r['LogS(mol/L)']):
                    y=r['LogS(mol/L)']
                    assert abs(y-np.log10(r['Solubility(mol/L)']))<.0001
                else:
                    if f.startswith('Big'):count['missing_molar_from_x']+=1
                    # Same solvent-volume convention as BigSolDB. Fixed water density approximation.
                    y=np.log10((x/(1-x))*(997.05/18.01528))
                assert np.isfinite(y)
                out.append(dict(source=field,smiles=s,key=k,taut=t,scaffold=g,mw=mw,logS=y,
                                temperature=r['Temperature_K'],doi=str(r['Source']),line=str(r['line'])))
        stats[f]=dict(count)
    return pd.DataFrame(out),stats

def main():
    keys,tauts=earlier()
    (CACHE/'legacy_keys.txt').write_text('\n'.join(sorted(keys))+'\n',encoding='utf8')
    df,info=pure()
    df['dt']=abs(df.temperature-298.15).round(4)
    df=df[~df.key.isin(keys) & ~df.taut.isin(tauts)].reset_index(drop=True)
    rows=[]
    for k,z in df.groupby('key'):
        if z.smiles.nunique()!=1:continue
        z=z[z.dt==z.dt.min()]
        # One vote per reference DOI. Prefer direct BigSolDB molarity on duplicate sources.
        yy=z.groupby('doi').apply(lambda q: (q[q.source=='BigSolDB 2.2'] if 'BigSolDB 2.2' in q.source.values else q).logS.median())
        rec={p:z.iloc[0][p] for p in ['smiles','key','taut','scaffold','mw']}
        rows.append(dict(**rec,source='+'.join(sorted(z.source.unique())),logS=float(yy.median()),
                         year=0,assays='water',docs='|'.join(sorted(z.doi.unique())),quality=1.,
                         lines='|'.join(z.line),temperature='|'.join(map(str,sorted(z.temperature.unique()))),
                         channel='pure_water',part='water'))
    w=pd.DataFrame(rows)
    w=w[~w.taut.duplicated(keep=False)].reset_index(drop=True)
    w.to_csv(CACHE/'water.csv',index=False)
    info.update(kept=len(w),sources=w.source.value_counts().to_dict(),old_keys=len(keys))
    dump(RESULTS/'water_audit.json',info)
    print(info)
if __name__=='__main__':main()
