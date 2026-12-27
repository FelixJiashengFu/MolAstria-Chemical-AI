"""Optional water series and extra aqueous literature set. An experimental series is one vote."""
from base14 import *
from collections import Counter,defaultdict
from statistics import median
def prepare():
    if (RES/'water-split.json').exists():raise FileExistsError('Already split')
    assert sha(NEW/'AqueousSolu.csv')=='c3280344faaa562c2083734c6e58c730b3ce6997ee329b3ed9c2af732cb1a732'
    assert sha(RAW/'BigSolDBv2.2.csv')=='6b63f86601369f92530bedf6b93c3fb92a2731390b28a0aabf55ad005acba401'
    assert sha(RAW/'MixtureSolDB.csv')=='be72940b1d9ba03eacf142cfb26e774b658617dbf8fefb3cfb96f27c4da5e51d'
    keys,tau,seen,protected=inherited()
    for r in lines(RES/'assay-index.csv'):
        assert r['key'] not in keys and r['taut'] not in tau
        keys[r['key']]='aid';tau[r['taut']]='aid'
    before=dict(keys)
    for r in lines(C/'series-index.csv'):
        keys.setdefault(r['key'],'series');tau.setdefault(r['taut'],'series')
    look={z['input']:z for z in lines(C/'aqueous-normalized.csv')}
    candidates=[];audit=Counter()
    for n,r in enumerate(lines(NEW/'AqueousSolu.csv'),2):
        z=look.get(r['smiles solute'])
        if not z:audit['invalid']+=1;continue
        if z['key'] in keys or z['taut'] in tau:audit['earlier']+=1;continue
        try:y=float(r['logS_aq_avg'])
        except (TypeError,ValueError):audit['empty']+=1;continue
        if not math.isfinite(y):audit['empty']+=1;continue
        candidates.append(dict(key=z['key'],taut=z['taut'],smiles=z['smiles'],scaffold=z['scaffold'],mw=z['mw'],src=r['general data source'],line=n,label=y))
    kc=Counter(r['key'] for r in candidates);tc=Counter(r['taut'] for r in candidates)
    aq=[];labels=[]
    for r in candidates:
        if kc[r['key']]>1 or tc[r['taut']]>1:audit['duplicate']+=1;continue
        r['idx']=len(aq)
        labels.append(dict(idx=r['idx'],y=r.pop('label')))
        aq.append(r)
    write(C/'sol_labels.csv',labels)
    write(RES/'sol-index.csv',aq)
    print('external aqueous',len(aq),audit)
    registry={(r['db'],int(r['row'])):r for r in lines(C/'series-index.csv')}
    sets=defaultdict(lambda:defaultdict(list));catalog={}
    for src,n,r in endpoints():
        if (src,n) not in registry:continue
        item=registry[src,n];T=round(float(item['temp']),3)
        if item['lane'] not in ('fit','test','cal','dev'):continue
        if keys[item['key']]!=item['lane'] or tau.get(item['taut'])!=item['lane']:continue
        if not 283.149<=T<=333.151:continue
        try:x=float(r['Solubility(mole_fraction)'])
        except (TypeError,ValueError):continue
        if not 0<x<1:continue
        y=math.log10((x/(1-x))*997.05/18.01528)
        doi=item['doi'].strip().lower()
        if not doi or doi in ('nan','na'):continue
        key=(item['key'],src,doi,item['solid'],item['smiles'])
        sets[key][T].append((y,n))
        catalog[item['smiles']]=item
    names=defaultdict(set)
    for key in sets:names[key[0]].add(key[-1])
    curves=[];q=defaultdict(list);outcome=defaultdict(list)
    for (k,src,doi,solid,sm),vals in sorted(sets.items()):
        if len(names[k])!=1:continue
        T=sorted(vals)
        if len(T)<3 or max(T)-min(T)<9.999:continue
        ref=min(T,key=lambda b:(abs(b-298.15),b))
        if abs(ref-298.15)>5.001:continue
        item=catalog[sm]
        lane=item['lane']
        curve=len(curves)
        curves.append(dict(curve=curve,key=k,db=src,doi=doi,solid=solid,ref_K=ref,part=lane,smiles=sm,taut=item['taut'],scaffold=item['scaffold'],mw=item['mw']))
        for t in T:
            y=median(a for a,_ in vals[t])
            q[lane].append(dict(curve=curve,t_K=t,rows='|'.join(str(n) for _,n in vals[t])))
            outcome[lane].append(dict(curve=curve,t_K=t,y=y))
    unique={}
    for r in curves:
        if r['key'] not in unique:unique[r['key']]=dict(idx=len(unique),**{p:r[p] for p in ('smiles','key','taut','scaffold','mw','part')})
        r['idx']=unique[r['key']]['idx']
    write(RES/'thermal-index.csv',list(unique.values()))
    write(RES/'curves.csv',curves)
    counts={}
    guard={}
    for part,g in outcome.items():
        write(C/f'water-{part}.csv',g)
        write(C/f'points-{part}.csv',q[part])
        sel=[r for r in curves if r['part']==part]
        counts[part]=dict(molecules=len(set(r['key'] for r in sel)),curves=len(sel),points=len(g))
        for r in sel:
            assert guard.setdefault(r['taut'],part)==part
    print('water',counts)
    save(RES/'water-split.json',dict(curves=counts,fresh_solprop=len(aq),solprop_audit=audit))
if __name__=='__main__':prepare()
