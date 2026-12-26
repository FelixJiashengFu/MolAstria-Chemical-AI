"""Assemble final aggregate evidence. Kept separate from the private experimental tables."""
import csv,math,hashlib,json,statistics as stats,collections
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
APP=ROOT/'MolAstria-1.3'
RES=BASE/'results'
PUB=APP/'results/v13'
DEST=ROOT/'outputs-v1.3'
def load(name):return json.loads((RES/name).read_text(encoding='utf8'))
def read(name):
    with (RES/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(fn,rows):
    with fn.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def mean(a):return stats.fmean(a)
def detailed(rows,ver,half):
    y=[float(r['y']) for r in rows]
    err=[float(r[ver])-float(r['y']) for r in rows]
    h=[float(r[half]) for r in rows]
    assert all(math.isfinite(v) for v in err+y+h) and min(h)>0
    ae=list(map(abs,err))
    tail=[e for e,z in zip(err,y) if z<=-6]
    total=sum((z-mean_y)**2 for mean_y in [mean(y)] for z in y)
    return dict(mae=mean(ae),bias=mean(err),rmse=math.sqrt(mean([e*e for e in err])),
        r2=1-sum(e*e for e in err)/total,over2=sum(e>2 for e in ae),
        below1=mean([e<=1 for e in ae]),coverage=mean([e<=v for e,v in zip(ae,h)]),width=2*mean(h),
        interval_score=mean([2*v+20*max(e-v,0.) for e,v in zip(ae,h)]),tail_n=len(tail),
        tail_mae=mean(map(abs,tail)) if tail else None,tail_bias=mean(tail) if tail else None)
ORDER=['biogen','kin_recent','chembl_s0','qdb','az','recent','aq_cbio','epa_test','water','aq_test','aq_ochem','aq_bigsol']
NAMES=['Biogen · pH 6.8','ChEMBL · 近年动力学','ChEMBL · 本征标注','QsarDB · 本征','AstraZeneca','近年文献','SolCbio3','EPA S2','新增纯水','AqSolDBc','OChem','BigSolDB']
def prepare():
    rows=read('final-paired.csv')
    assert len(rows)==10162 and len({r['key'] for r in rows})==9887
    qdb=read('qdb-results.csv')
    for r in qdb:
        r.update(panel='qdb',v13=r['logS'],half13=float(r['upper90'])-float(r['logS']),
            half12=float(r['upper12'])-float(r['v12']),initial13=r['intrinsic_direct_logS'],
            initial_half13=float(r['intrinsic_direct_upper90'])-float(r['intrinsic_direct_logS']),endpoint='intrinsic')
    assert len(qdb)==43 and not {r['key'] for r in qdb}&{r['key'] for r in rows}
    first=load('evaluation.json')['models']
    transfer=load('transfer.json')
    results=[]
    for k,(p,name) in enumerate(zip(ORDER,NAMES)):
        g=[r for r in rows+qdb if r['panel']==p]
        v12=detailed(g,'v12','half12')
        v13=detailed(g,'v13','half13')
        v13a=detailed(g,'initial13','initial_half13')
        ci=transfer[p]['all']['vs_v12']['ci'] if p in transfer else first[p]['scaffolds']
        reference=transfer[p]['all'] if p in transfer else first[p]
        for key,val in [('v12',v12),('v13',v13)]:
            for field in ('mae','bias','rmse','r2','over2','coverage','width','interval_score'):
                assert abs(reference[key][field]-val[field])<1e-8,(p,key,field)
        results.append(dict(panel=p,name=name,n=len(g),unique_keys=len(set(r['key'] for r in g)),endpoint=g[0]['endpoint'],
            evidence='new' if p in ('biogen','kin_recent','qdb') else ('followup' if p=='chembl_s0' else 'legacy'),
            mae12=v12['mae'],mae13=v13['mae'],delta=v13['mae']-v12['mae'],ci_low=ci['lo'],ci_high=ci['hi'],
            scaffold_count=ci['n'],raw13_mae=v13a['mae'],raw13_cov=v13a['coverage'],raw13_width=v13a['width'],
            auto13_mae=mean(abs(float(r['auto'])-float(r['y'])) for r in g) if p!='qdb' else None,
            fast10_mae=mean(abs(float(r['fast'])-float(r['y'])) for r in g) if p!='qdb' else None,
            **{a+version:metric for version,rec in [('12',v12),('13',v13)] for a,metric in rec.items() if a!='mae'}))
    PUB.mkdir(parents=True,exist_ok=True)
    DEST.mkdir(exist_ok=True)
    save(PUB/'metrics.csv',results)
    save(PUB/'limits.csv',read('bounds.csv'))
    save(PUB/'local.csv',read('local-simulation.csv'))
    summary=dict(panels=results,physical=load('physical-report.json'),limits=read('bounds.csv'),
                 local=read('local-simulation.csv'),test_rows=len(rows),test_keys=len({r['key'] for r in rows}),
                 gpu_cpu=load('final-live.json'),source_hashes={k:hashlib.sha256((RES/k).read_bytes()).hexdigest()
                     for k in ['split.lock.json','decisions.lock.json','model.lock.json','support.lock.json',
                        'qdb-predictions.lock.json','physical.lock.json','final-paired.csv','qdb-results.csv']})
    (PUB/'overview.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print('Independent aggregate recomputation passed',len(results),'panels',len(rows),'rows +',len(qdb),'QDB.')
    return summary
if __name__=='__main__':prepare()
