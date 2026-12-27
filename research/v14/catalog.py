"""Normalize unique incoming structures without numerical outcomes."""
from inventory import *
import os,sys,json,gzip,time
def one(sm):
    from research.training.identity import characterize
    try:return characterize(sm)
    except (ValueError,OverflowError,RuntimeError,TypeError):return None
def run(name,rows):
    start=time.time()
    out=C/(name+'-normalized.csv')
    pairs={s for ref,s in rows if s}
    print(name,'inputs',len(rows),'strings',len(pairs),flush=True)
    with out.open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['input','smiles','key','scaffold','taut','mw'])
        for j,s in enumerate(sorted(pairs)):
            value=one(s)
            if value:w.writerow([s,*value])
            if j and j%5000==0:print('normalized',j,'seconds',round(time.time()-start,2),flush=True)
    print('finished',name,'seconds',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='s1996':
            with gzip.open(NEW/'aid1996.csv.gz','rt',encoding='utf8') as f:
                run(name,[(r['PUBCHEM_CID'],r['PUBCHEM_EXT_DATASOURCE_SMILES']) for r in csv.DictReader(f)])
        elif name in ['aid1615','ncats']:run(name,[(r['PUBCHEM_CID'],r['PUBCHEM_EXT_DATASOURCE_SMILES']) for r in lines(NEW/(name+'.csv')) if r['PUBCHEM_CID']])
        else:raise ValueError(name)
