"""Assay partitioning and separation before any predictor is fit."""
from inventory import *
from catalog import one
from collections import Counter,defaultdict
import hashlib,os,json,gzip,re
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,r):p.write_text(json.dumps(r,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def stable(s):return int(hashlib.sha256(('MolAstria14/1/'+s).encode()).hexdigest()[:13],16)/16**13
def source(tag):
    if tag=='ncats':yield from (r for r in lines(NEW/'ncats.csv') if r['PUBCHEM_SID'])
    else:
        with gzip.open(NEW/'aid1996.csv.gz','rt',encoding='utf8') as fp:yield from csv.DictReader(fp)
def processed(tag):
    lookup={r['input']:r for r in lines(C/(tag+'-normalized.csv'))}
    counts=Counter()
    candidates=defaultdict(list)
    for r in source(tag):
        counts['all']+=1
        sid=r['PUBCHEM_SID'];cid=r['PUBCHEM_CID'];sm=r['PUBCHEM_EXT_DATASOURCE_SMILES']
        if not cid.isdigit() or not sid.isdigit() or not sm:counts['no_cid_or_graph']+=1;continue
        z=lookup.get(sm)
        if not z:
            a=one(sm)
            if a is None:counts['scope']+=1;continue
            z=dict(zip(('smiles','key','scaffold','taut','mw'),a))
            z['mw']=str(z['mw'])
        if not any(s in z['smiles'] for s in ('n','N')):counts['no_nitrogen']+=1;continue
        if tag=='s1996':
            if r['Test Concentration_1']!='200':counts['dose']+=1;continue
            comment=r['Solubility at pH 7.4_Comment_1'].lower()
            if 'source' in comment or 'residue' in comment or 'low volume' in comment:counts['flag']+=1;continue
            rel=r['Solubility at pH 7.4_Qualifier_Mean']
            val=r['Solubility at pH 7.4_Mean']
            if rel!=r['Solubility at pH 7.4_Qualifier_1']:counts['mismatch']+=1;continue
        else:
            m=re.fullmatch(r'([<>]?)([0-9]+(?:[.][0-9]+)?)',r['Kinetic Aqueous Solubility (ug/mL)'].strip())
            if not m:counts['missing']+=1;continue
            rel=m[1] or '=';val=m[2]
        if not val or rel not in ('=','<','>'):counts['unsupported']+=1;continue
        val=float(val)
        if not math.isfinite(val) or val<=0:counts['value']+=1;continue
        cand={k:z[k] for k in ('key','taut','smiles','scaffold','mw')}
        cand.update(aid='1996' if tag=='s1996' else '1645848',sid=sid,cid=cid,relation=rel,mass=val)
        candidates[z['key']].append(cand)
    rows=[]
    for k,g in candidates.items():
        if len(g)!=1:counts['repeated_key']+=len(g);continue
        rows.append(g[0])
    family=Counter(r['taut'] for r in rows)
    counts['repeated_taut']=sum(family[r['taut']]>1 for r in rows)
    return [r for r in rows if family[r['taut']]==1],counts
def main():
    if (RES/'assay-split.json').exists():raise FileExistsError('Use an empty experiment')
    keys,tau,seen,protected=inherited()
    input_paths=[NEW/'aid1996.csv.gz',NEW/'ncats.csv',NEW/'aid1996.json',NEW/'ncats.json',NEW/'aid1996-sids.json',BASE/'protocol.md',OLD/'results/partitions.csv',OLD/'cache/qdb-new.csv',BASE/'split.py',BASE/'inventory.py',APP/'model-files.json']
    assert sha(input_paths[0])=='061012bc1b56c5898c3eb4d224f7494650178d2e7e519e84d90ff6b226911083'
    assert sha(input_paths[1])=='081904a6292637bb16a59de66b8d648729dd1b583a566c532ff32e60fceba1a2'
    rawids=load(NEW/'aid1996-sids.json')['InformationList']['Information'][0]['SID']
    assert len(rawids)==57859 and {int(r['PUBCHEM_SID']) for r in source('s1996')}==set(rawids)
    audit={}
    datasets={}
    for tag in ('ncats','s1996'):
        parsed,count=processed(tag)
        fresh=[]
        for r in parsed:
            if r['key'] in keys:count['inherited_key']+=1;continue
            if r['taut'] in tau:count['inherited_taut']+=1;continue
            fresh.append(r)
        datasets[tag]=fresh;audit[tag]=count
        print(tag,'remaining',len(fresh),count,flush=True)
    ext=datasets['ncats']
    exk={r['key'] for r in ext}
    extau={r['taut'] for r in ext}
    avoid=protected | ({r['scaffold'] for r in ext}-seen)
    # Keep the acyclic family and benzene in a single incoming lane as well.
    rows=[]
    for r in datasets['s1996']:
        if r['key'] in exk or r['taut'] in extau:audit['s1996']['ncats_priority']+=1;continue
        if r['scaffold'] in avoid:audit['s1996']['protected_scaffold']+=1;continue
        v=stable(r['scaffold'])
        r['part']='fit' if v<.72 else ('dev' if v<.80 else ('prob' if v<.86 else ('interval' if v<.91 else 'test')))
        rows.append(r)
    for r in ext:r['part']='external'
    rows+=ext
    rows.sort(key=lambda r:(r['aid'],r['key']))
    assert len({r['key'] for r in rows})==len(rows)==len({r['taut'] for r in rows})
    scaffold_sets={};label_paths=[];summary={}
    for i,r in enumerate(rows):
        assert not (r['key'] in keys or r['taut'] in tau)
        r['idx']=i
        r['old_scaffold']=int(r['scaffold'] in seen)
    for p in ['fit','dev','prob','interval','test','external']:
        g=[r for r in rows if r['part']==p]
        assert g and len(g)>100
        labs=[dict(idx=r['idx'],relation=r['relation'],mg_L=r['mass']) for r in g]
        fn=C/f'{p}_assay.csv';write(fn,labs);label_paths.append(fn)
        sc={r['scaffold'] for r in g};scaffold_sets[p]=sc
        summary[p]=dict(keys=len(g),scaffolds=len(sc),relations=dict(Counter(r['relation'] for r in g)),unseen=sum(not r['old_scaffold'] for r in g))
        print(p,summary[p],flush=True)
    for a in ('fit','dev','prob','interval','test'):
        for b in ('fit','dev','prob','interval','test'):
            if a!=b:assert not scaffold_sets[a]&scaffold_sets[b]
    assert not scaffold_sets['fit']&protected
    for r in rows:del r['relation'],r['mass']
    write(RES/'assay-index.csv',rows)
    save(RES/'assay-split.json',dict(rules=audit,partitions=summary,unique=len(rows),
        input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in input_paths+label_paths+[RES/'assay-index.csv']}))
if __name__=='__main__':main()
