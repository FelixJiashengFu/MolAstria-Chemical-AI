"""Read only solution measurements and SMILES. No other assay is used."""
from scan import BASE,OLD,read,normalize,history
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib,collections,math
def main():
    path=BASE/'raw/biogen.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b'
    _,route=history()
    col='LOG SOLUBILITY PH 6.8 (ug/mL)'
    rows=[(r['SMILES'],r[col],i) for i,r in enumerate(read(path),2) if r[col].strip()]
    assert len(rows)==2173
    with ProcessPoolExecutor(3) as pool:chem=list(pool.map(normalize,[s for s,y,i in rows],chunksize=10))
    print('Biogen',collections.Counter(map(route,chem)))
    with open(BASE/'cache/biogen.csv','w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames='smi smiles key scaffold taut mw rid route y'.split())
        wr.writeheader()
        for (s,val,i),info in zip(rows,chem):
            if not info:continue
            sm,k,sc,t,mw=info
            wr.writerow(dict(smi=s,smiles=sm,key=k,scaffold=sc,taut=t,mw=mw,rid=i,route=route(info),y=float(val)-3-math.log10(mw)))
if __name__=='__main__':main()
