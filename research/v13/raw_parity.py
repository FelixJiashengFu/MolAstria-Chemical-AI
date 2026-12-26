"""End-to-end parity check on all exact panels plus a sample of bound-only experiments."""
from scan import APP,BASE,read
from molsol.predict import Predictor
from molsol.assisted import LabPredictor
from molsol.common import dump
import numpy as np,sys,time,pathlib
D=BASE/'results'
def main():
    rng=np.random.default_rng(1337)
    rows=read(D/'final-paired.csv')
    physical={int(r['idx']):r for r in read(D/'lab-assisted.csv')}
    qdb=read(D/'qdb-results.csv')
    for r in qdb:r.update(v13=r['logS'],half13=float(r['upper90'])-float(r['logS']),panel='qdb',endpoint='intrinsic',idx=-1)
    rows+=qdb
    test=[]
    for name in sorted(set(r['panel'] for r in rows)):
        group=[r for r in rows if r['panel']==name]
        test.extend(rng.choice(group,size=min(8,len(group)),replace=False).tolist())
    all_out={}
    for device in ['cpu','cuda']:
        model=Predictor(device,'1.3')
        lab=LabPredictor()
        t=time.monotonic()
        profiles=model.predict_profiles([r['smiles'] for r in test])
        elapsed=time.monotonic()-t
        diffs=[];extras=[]
        for r,z in zip(test,profiles):
            entry=z[r['endpoint']]
            assert 'error' not in entry and not entry['in_training']
            diffs.append([abs(entry['logS']-float(r['v13'])),abs(entry['upper90']-entry['logS']-float(r['half13']))])
            if r['panel']=='aq_cbio':
                a=physical[int(r['idx'])]
                v=lab.estimate(entry,mp_c=a['mp_C'],logp=a['neutral_logP'])
                extras.append(abs(v['assisted_logS']-float(a['assisted'])))
        actual=np.array(diffs)
        print(device,len(test),round(elapsed,4),actual.max(0),max(extras),flush=True)
        if actual.max()>.001 or max(extras)>.001:
            for r,err in zip(test,actual):
                if err.max()>.001:print(r['idx'],r['panel'],err)
            raise ValueError('Cached-vs-raw mismatch')
        all_out[device]=dict(n=len(test),max_point=actual[:,0].max(),max_half=actual[:,1].max(),max_lab=max(extras),seconds=elapsed)
        del model
    dump(D/'parity.json',all_out)
if __name__=='__main__':main()
