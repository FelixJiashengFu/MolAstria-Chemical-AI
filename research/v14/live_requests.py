"""Deterministic end-to-end audit of model packages and retained registered outputs."""
from base14 import *
from molsol.readouts14 import calibrated_prob,assay_interval
def prepare():
    check('final')
    cases=[]
    expected=[]
    def add(kind,entry,vals):
        cases.append(dict(kind=kind,smiles=entry['smiles'],id=len(cases)))
        expected.append(vals)
    cal=load(V14/'model.json')['calibration']
    for lane in ['test','external']:
        rows=[r for r in lines(RES/'assay-index.csv') if r['part']==lane]
        with np.load(C/f'blind-{lane}.npz') as z:
            p=calibrated_prob(z['logits'],cal['probability'])
            lower,upper=assay_interval(z,cal['interval'])
            for i in np.linspace(0,len(rows)-1,144,dtype=int):
                add(lane,rows[i],dict(prob10=p[i,1],q=z['point'][i],q_low=lower[i],q_high=upper[i]))
    for kind,n in [('legacy',196),('sol',24),('thermal',39)]:
        if kind=='legacy':rows=[r for r in lines(OLD/'results/partitions.csv') if r['split']=='test']
        else:rows=[r for r in lines(RES/f'{kind}-index.csv') if r.get('part','test')=='test']
        with np.load(C/f'blind-{kind}.npz') as z:
            for i in np.linspace(0,len(rows)-1,n,dtype=int):
                assert z['keys'][i]==rows[i]['key']
                pred=dict(water=z['old_water'][i])
                if kind!='thermal':
                    pred.update(dict(intrinsic=z['old_intrinsic'][i]))
                    for ep in ['auto','buffer','kinetic','literature']:
                        pred[ep]=z[ep+'_pred'][i]
                        pred[ep+'_half']=z[ep+'_half'][i]
                add(kind,rows[i],pred)
    for r in lines(OLD/'results/qdb-results.csv'):
        add('qdb',r,dict(intrinsic=float(r['logS'])))
    assert len(cases)==590
    save(C/'live-input.json',cases)
    save(C/'live-expected.json',[{k:float(v) for k,v in r.items()} for r in expected])
    print('Raw SMILES cases',len(cases))
def compare(names):
    want=load(C/'live-expected.json')
    cases=load(C/'live-input.json')
    reports={};baseline=None
    for name in names:
        result=load(C/f'live-{name}.json')
        output=result.pop('results')
        assert len(output)==len(cases)==len(want)
        errors=collections.defaultdict(list)
        parity=collections.defaultdict(list)
        for i,(ans,ref) in enumerate(zip(output,want)):
            for k,v in ref.items():
                assert math.isfinite(ans[k]),(i,k,ans[k])
                errors[k].append(abs(ans[k]-v))
            if baseline is not None:
                for k,v in baseline[i].items():
                    if isinstance(v,(int,float)) and not isinstance(v,bool):
                        parity[k].append(abs(ans[k]-v))
                    else:assert v==ans[k],(name,i,k,v,ans[k])
        def metrics(groups):
            return {k:dict(n=len(v),maximum=float(np.max(v)),mean=float(np.mean(v)),p99=float(np.percentile(v,99))) for k,v in sorted(groups.items())}
        if baseline is None:baseline=output
        report=dict(cache=metrics(errors),vs_cpu=metrics(parity),speed=result)
        reports[name]=report
        for key in ('cache','vs_cpu'):
            top=sorted(report[key].items(),key=lambda it:it[1]['maximum'],reverse=True)[:4]
            print(name,key,[(k,round(v['maximum'],7),round(v['mean'],8)) for k,v in top])
        print('time',result)
    save(RES/'live-replay.json',reports)
if __name__=='__main__':prepare() if not sys.argv[1:] else compare(sys.argv[1:])
