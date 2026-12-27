"""Independent raw structure replay and scalar check of inequality/threshold semantics."""
from base14 import *
from split import source
from encode import lower_priority
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import re
def regenerate(pair):
    from research.training.identity import characterize
    raw,canon=pair
    model=characterize(raw)
    assert model[0]==canon
    return model
def report():
    lower_priority()
    for part in ('inputs','choice','probability','calibration','final'):check(part)
    index=list(lines(RES/'assay-index.csv'))
    lookup={(v['aid'],v['sid']):v for v in index}
    seen=set()
    pairs=[]
    labels={r['idx']:r for name in ('fit','dev','prob','interval','test','external') for r in lines(C/(name+'_assay.csv'))}
    assert len(index)==len(lookup)==len(labels)
    n=0;m=0
    registry=Counter()
    structures={}
    new_mask={}
    for aid,tag in [('1996','s1996'),('1645848','ncats')]:
        count=0
        for row in source(tag):
            key=aid,row['PUBCHEM_SID']
            z=lookup.get(key)
            if not z:continue
            assert key not in seen and z['cid']==row['PUBCHEM_CID']
            seen.add(key)
            count+=1
            value=labels[z['idx']]
            if tag=='s1996':
                mass=float(row['Solubility at pH 7.4_Mean'])
                rel=row['Solubility at pH 7.4_Qualifier_Mean']
                assert float(row['Test Concentration_1'])==200.
            else:
                cell=row['Kinetic Aqueous Solubility (ug/mL)'].strip()
                rel=cell[0] if cell[0] in '<>' else '='
                mass=float(cell.lstrip('<>'))
            assert mass==float(value['mg_L']) and rel==value['relation']
            mw=float(z['mw'])
            truth=[]
            for t in (1.,10.,30.):
                response=-1
                if .0001*mw<=t<=.150*mw:
                    if rel=='=':response=int(mass>=t)
                    elif rel=='<' and t>=mass:response=0
                    elif rel=='>' and t<=mass:response=1
                truth.append(response)
            lower=-math.inf if rel=='<' else mass
            upper=math.inf if rel=='>' else mass
            qlo=min(140.,max(3.,1000.*lower/mw))
            qhi=min(140.,max(3.,1000.*upper/mw))
            new_mask[z['idx']]=(truth,qlo==qhi,math.log10(qlo))
            structures[key]=row['PUBCHEM_EXT_DATASOURCE_SMILES']
            registry[(z['part'],rel)]+=1
        print('Official record fields aligned',aid,count,flush=True)
    assert len(seen)==len(index)
    for name in ['fit','dev','prob','interval','test','external']:
        g=[r for r in index if r['part']==name]
        q,ok,dy,mw=assay_labels([dict(r,**{k:labels[r['idx']][k] for k in ('relation','mg_L')}) for r in g])
        for i,r in enumerate(g):
            truth,sure,response=new_mask[r['idx']]
            assert dy[i].tolist()==truth and bool(ok[i])==sure and (not sure or abs(q[i]-response)<2e-7)
            n+=3;m+=int(sure)
    print('Threshold cells verified',n,'Q known',m,flush=True)
    keys,tauts,train,protected=inherited()
    by_part=collections.defaultdict(set)
    for r in index:
        assert r['key'] not in keys and r['taut'] not in tauts
        by_part[r['part']].add(r['scaffold'])
    overlap={lane:len(by_part['fit']&by_part[lane]) for lane in by_part if lane!='fit'}
    assert not any(overlap[lane] for lane in ('dev','prob','interval','test'))
    assert not by_part['fit']&protected
    assert not ((by_part['external']&by_part['fit'])-train)
    job=[(structures[(r['aid'],r['sid'])],r['smiles']) for r in index]
    del structures,labels,lookup,keys,tauts,new_mask
    with ProcessPoolExecutor(max_workers=2,initializer=lower_priority) as pool:
        for i,(r,z) in enumerate(zip(index,pool.map(regenerate,job,chunksize=128),strict=True)):
            assert z[1:4]==(r['key'],r['scaffold'],r['taut']),r['idx']
            assert abs(z[4]-float(r['mw']))<1e-6
            if i%10000==0:print('RDKit regenerated from raw PUG record',i,flush=True)
    audit=dict(records=len(index),source_replay='PubChem raw structures and original numerical fields',
               identity_mismatches=0,threshold_cells=n,determinate_q=m,endpoint_mismatches=0,
               introduced_overlap_with_earlier_protected_families=0,fit_scaffolds_shared_with=overlap,
               previous_keys=0,previous_tautomers=0)
    print(audit)
    save(RES/'source-audit.json',audit)
if __name__=='__main__':report()
