import os,sys,gzip,json,collections,re,csv,math,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'MolAstria-1.2'
APP=BASE.parent/'MolAstria-1.3'
sys.path.insert(0,str(APP))
from research.training.identity import characterize
from research.training import assays
from rdkit import rdBase

def normalize(s):
    try: return characterize(s)
    except (ValueError,RuntimeError,OverflowError):return None

def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def history():
    hist=read(OLD/'results/history.csv')
    new=read(OLD/'results/split.csv')
    for r in new:r['panel']=r['part'] if r['usable']=='True' else 'failed_'+r['part']
    fit=[r for r in hist+new if r['panel'] in ('train','aq_fit','epa_learn')]
    assert len(fit)==15724
    notfit=[r for r in hist+new if r['panel'] not in ('train','aq_fit','epa_learn')]
    k={r['key'] for r in notfit}
    t={r['taut'] for r in notfit}
    sf={r['scaffold'] for r in notfit}-{r['scaffold'] for r in fit}
    other=read(OLD/'results/protected.csv')
    k.update(r['key'] for r in other)
    t.update(r['taut'] for r in other)
    fitk={r['key'] for r in fit}
    # The historical raw index also covers the old AQ and OChem source tables.
    k.update(set((OLD/'cache/legacy_keys.txt').read_text().splitlines())-fitk)
    def route(info):
        if not info:return 'parse'
        s,key,sc,taut,mw=info
        if key in k:return 'protected_key'
        if taut in t:return 'protected_taut'
        if sc in sf:return 'reserved_scaffold'
        return 'fit' if key in fitk else 'new'
    return fit,route

def endpoint(r):
    # Reuse release-1.2 assay checks. Admit additional explicitly labeled endpoints
    # with the corresponding token removed only for the exclusion expression.
    rel=r['standard_relation']
    if rel not in ('<','>','<=','>=','=') or rel!=r['relation'] or r['assay_chembl_id']==assays.AZ: return
    text=' '.join((r['assay_description'] or '').lower().split())
    kind='aqueous'
    if re.search(r'\bintrinsic\b',text):
        kind='intrinsic'
        text=re.sub(r'\bintrinsic\b','aqueous',text)
    elif re.search(r'\bkinetic(?:ally)?\b',text):
        kind='kinetic'
        text=re.sub(r'\bkinetic(?:ally)?\b','aqueous',text)
    elif rel=='=':return
    try:channel,q,ph=assays.screen(dict(r,assay_description=text,standard_relation='=',relation='='))
    except (ValueError,TypeError):return
    return kind,channel,ph,q

def entries():
    for p in sorted((OLD/'raw/chembl').glob('Solubility-*.json.gz')):
        for r in json.load(gzip.open(p))['activities']:
            extra=endpoint(r)
            if extra is None: continue
            kind,ch,ph,q=extra
            yield dict(source='ChEMBL 37',smi=r['canonical_smiles'],kind=kind,channel=ch,ph=ph,quality=q,
                assid=r['assay_chembl_id'],doc=r['document_chembl_id'],year=r['document_year'],
                rid=r['activity_id'],unit=r['standard_units'],value=r['standard_value'],rel=r['standard_relation'],desc=r['assay_description'])
    for source,fn,col in [('SolCbio3','SolCbio3Database_v1.csv','logS'),('Lovric','lovric.csv','logS0')]:
        for n,r in enumerate(read(BASE/'raw'/fn),2):
            yield dict(source=source,smi=r['smiles'],kind='intrinsic',channel='intrinsic',ph='',quality=1,assid='',
                        doc=r.get('Ref_logS',''),year=0,rid=r.get('id',n),unit='logM',value=r[col],rel='=',desc='')

def main():
    from concurrent.futures import ProcessPoolExecutor
    fit,route=history()
    rows=list(entries())
    print('input',collections.Counter((r['source'],r['kind'],r['rel']) for r in rows),flush=True)
    smis=sorted(set(r['smi'] for r in rows))
    print('normalizing',len(smis),flush=True)
    with ProcessPoolExecutor(4) as pool:lk=dict(zip(smis,pool.map(normalize,smis,chunksize=12)))
    tally=collections.Counter()
    with (BASE/'cache/extra.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])+['route','smiles','key','scaffold','taut','mw'])
        wr.writeheader()
        for r in rows:
            info=lk[r['smi']]
            reason=route(info)
            tally[r['source'],r['kind'],r['rel'],reason]+=1
            if info is not None:
                sm,k,sc,t,mw=info
                wr.writerow(dict(r,route=reason,smiles=sm,key=k,scaffold=sc,taut=t,mw=mw))
    for k,n in sorted(tally.items()):print(*k,n)
if __name__=='__main__': main()
