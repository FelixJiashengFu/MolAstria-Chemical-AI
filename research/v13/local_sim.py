"""Retrospective sample-matched calibration simulation. Reserved reference labels only."""
from data import *
from molsol.local_calibration import digest,fit_parameters
def stats(y,mid,half):
    err=np.abs(y-mid)
    return {'mae':err.mean(),'coverage':(err<=half).mean(),'width':half.mean()*2,
            'interval_score':2*half.mean()+20*np.maximum(err-half,0).mean(),'bias':(mid-y).mean()}
def split(g):
    # Fixed scaffold groups: select as many entire groups as fit in the reference budget.
    budget=min(120,int(.35*len(g)))
    count=g.scaffold.value_counts()
    chosen=set()
    for s in sorted(count.index,key=lambda s:digest('demo/'+s)):
        if count[s]<=budget:
            chosen.add(s)
            budget-=count[s]
        if not budget:break
    return g.scaffold.isin(chosen)
def main():
    d=tab(OUT/'final-paired.csv')
    rows=[]
    for panel,g in d[d.rel=='='].groupby('panel'):
        g=g.drop_duplicates('key').drop_duplicates('taut').copy()
        flag=split(g)
        ref=g[flag]
        target=g[~flag]
        assert set(ref.scaffold).isdisjoint(target.scaffold)
        if len(ref)<12:continue
        a=fit_parameters(ref.key.tolist(),ref.v13.values,ref.half13.values,ref.y.values)
        raw=stats(target.y.values,target.v13.values,target.half13.values)
        adj=stats(target.y.values,target.v13.values+a['offset'],target.half13.values*a['multiplier'])
        rows.append(dict(panel=panel,endpoint=g.endpoint.iloc[0],n_ref=len(ref),n_score=len(target),**a,
            **{'base_'+k:v for k,v in raw.items()},**{'local_'+k:v for k,v in adj.items()}))
        if panel=='biogen':
            ref[['smiles','y','endpoint']].rename(columns={'smiles':'SMILES','y':'observed_logS'}).to_csv(C/'lab-references.csv',index=False)
            target[['ref','smiles']].head(4).rename(columns={'ref':'id','smiles':'SMILES'}).to_csv(C/'lab-queries.csv',index=False)
            dump(C/'lab-check.json',dict(params=a,calibrated=(target.v13.values[:4]+a['offset']).tolist()))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'local-simulation.csv',index=False)
    print(df[['panel','n_ref','n_score','base_mae','local_mae','base_coverage','local_coverage','base_width','local_width']].round(3).to_string(index=False))
if __name__=='__main__':main()
