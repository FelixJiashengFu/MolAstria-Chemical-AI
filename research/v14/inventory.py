"""Structure-only review of available temperature series. Do not read held-out solubilities."""
import csv,collections,sys,pathlib,math
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent;APP=ROOT/'MolAstria-1.4'
OLD=ROOT/'lab13';RAW=ROOT/'MolAstria-1.2/raw'; C=BASE/'cache';RES=BASE/'results';NEW=BASE/'raw'
sys.path.insert(0,str(APP))
def lines(f):
    with Path(f).open('r',newline='',encoding='utf-8-sig') as fd:yield from csv.DictReader(fd)
def write(tab,rows):
    with Path(tab).open('w',newline='',encoding='utf8') as fd:
        out=csv.DictWriter(fd,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)
def inherited():
    keys={}; tauto={};seen=set();reserve=set()
    for r in lines(OLD/'results/partitions.csv'):
        lane=r['split']
        keys[r['key']]=lane;tauto[r['taut']]=lane
        if lane=='fit':seen.add(r['scaffold'])
        else:reserve.add(r['scaffold'])
    for r in lines(OLD/'cache/qdb-new.csv'):
        keys[r['key']]='test';tauto[r['taut']]='test';reserve.add(r['scaffold'])
    for fn in ('history','split','protected'):
        for r in lines(ROOT/'MolAstria-1.2/results'/f'{fn}.csv'):
            keys.setdefault(r['key'],'reserved');tauto.setdefault(r['taut'],'reserved')
            reserve.add(r['scaffold'])
    for k in (ROOT/'MolAstria-1.2/cache/legacy_keys.txt').read_text(encoding='utf8').splitlines():keys.setdefault(k,'raw')
    return keys,tauto,seen,reserve-seen

def endpoints():
    for fn,src in [('BigSolDBv2.2.csv','big'),('MixtureSolDB.csv','mix')]:
        for n,r in enumerate(lines(RAW/fn),2):
            if src=='big':ok=r['Solvent']=='water' and r['SMILES_Solvent']=='O'
            else:
                ok=r['IsPureSolventEndpoint'].lower()=='true' and any(r['Solvent'+str(i)]=='water' and r['SMILES_Solvent'+str(i)]=='O' and float(r['Fraction_Solvent'+str(i)])==1 and float(r['Fraction_Solvent'+str(3-i)])==0 for i in (1,2))
            if ok:yield src,n,r
def main():
    from research.training.identity import characterize
    keys,tau,seen,res=inherited()
    rows=[]
    observed={}
    for src,n,r in endpoints():
        smi=r['SMILES_Solute']
        if smi not in observed:
            try:observed[smi]=characterize(smi)
            except Exception:observed[smi]=None
        if not observed[smi]:continue
        sm,k,sc,t,mw=observed[smi]
        lane=keys.get(k,tau.get(t,'unused'))
        if k in keys and t in tau and tau[t]!=keys[k]:lane='mismatch'
        T=float(r['Temperature_K'])
        rows.append(dict(db=src,row=n,smiles=sm,key=k,taut=t,scaffold=sc,mw=mw,lane=lane,protect=sc in res,temp=T,doi=r['Source'],solid=r.get('solid_form_label','')))
    write(C/'series-index.csv',rows)
    for group in [False,True]:
        counts=collections.defaultdict(set)
        for r in rows:
            if 278<=r['temp']<=353.2:counts[r['key'],r['lane'],r['doi'] if group else '',r['solid'] if group else ''].add(round(r['temp'],2))
        print('per paper',group, 'n temperatures',len(rows))
        for m in [1,3,5]:
            print(m,collections.Counter(lane for (k,lane,doi,solid),v in counts.items() if len(v)>=m),len({k for (k,lane,doi,solid),v in counts.items() if len(v)>=m}))
    print('old keys',collections.Counter(keys.values()))
if __name__=='__main__':main()
