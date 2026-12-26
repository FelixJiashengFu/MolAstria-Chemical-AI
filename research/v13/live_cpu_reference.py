"""Match raw SMILES, endpoint, order and batch size on both CPU clients."""
import sys,os,time
from scan import BASE,APP,read
from molsol.predict import Predictor
import numpy as np,json
from pathlib import Path
def main():
    root=BASE/'results'
    rows=read(root/'final-paired.csv')
    qdb=read(root/'qdb-results.csv')
    for r in qdb:r.update(panel='qdb',endpoint='intrinsic',idx='-1',v13=r['logS'])
    source={(r['panel'],r['idx'],r['key']):r for r in rows+qdb}
    comparison=read(root/'portable-full.csv')
    assert len(comparison)==len(rows)+len(qdb)==len(source)
    ref=Predictor(device='cpu',continuation='1.3')
    start=time.time()
    delta=[];point=[];peak=[];batch=[]
    for i in range(0,len(comparison),24):
        compiled=comparison[i:i+24]
        raw=[source[item['panel'],item['idx'],item['key']] for item in compiled]
        profiles=ref.predict_profiles([r['smiles'] for r in raw])
        for j,(r,cm,out) in enumerate(zip(raw,compiled,profiles)):
            predicted=out[r['endpoint']]
            e=[abs(predicted[name]-float(cm[name])) for name in ('logS','lower90','upper90')]
            delta.append(e)
            point.append(abs(predicted['logS']-float(r['v13'])))
            batch.append([i+j,r['idx'],predicted['logS'],predicted['lower90'],predicted['upper90']])
            if max(e)>.0001:peak.append(dict(panel=r['panel'],idx=r['idx'],error=e))
        if i%1200==0:print('live CPU',len(delta),round(time.time()-start,1),np.max(delta,axis=0),flush=True)
    result=dict(n=len(delta),max_point=float(np.max(delta,axis=0)[0]),max_lo=float(np.max(delta,axis=0)[1]),max_hi=float(np.max(delta,axis=0)[2]),
        max_native_vs_saved=max(point),above_001=sum(max(r)>.001 for r in delta),elapsed_s=time.time()-start,largest=peak)
    print(result,flush=True)
    (root/'cpu-vs-portable.json').write_text(json.dumps(result,indent=2))
    import csv
    with (root/'live-cpu-values.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','idx','logS','lower90','upper90']);w.writerows(batch)
    if np.max(delta)>.001:raise ValueError('Live clients disagree on a hard split. See cpu-vs-portable.json.')
if __name__=='__main__':main()
