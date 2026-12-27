"""Run this inside the package to exercise the public API on independent raw SMILES."""
from pathlib import Path
import time,json,sys,os
import numpy as np
here=Path.cwd()
sys.path.insert(0,str(here))
from molsol.predict import Predictor
from molsol.endpoint_catalog import ENDPOINTS14
from molsol.common import ROOT
assert ROOT.resolve()==here.resolve()
cache=Path(__file__).resolve().parent/'cache'
inputs=json.loads((cache/'live-input.json').read_text(encoding='utf8'))
tag=sys.argv[1]
t=time.perf_counter()
p=Predictor.latest('cuda' if tag=='gpu' else 'cpu')
init=time.perf_counter()-t
results=[]
start=time.perf_counter()
for k in range(0,len(inputs),32):
    batch=inputs[k:k+32]
    smiles=[r['smiles'] for r in batch]
    preds=p.predict_profiles(smiles,ENDPOINTS14+('screen74',))
    for r,profile in zip(batch,preds):
        out={}
        for ep in ENDPOINTS14:
            row=profile[ep]
            assert 'error' not in row,(r['id'],ep,row.get('error'))
            out[ep]=row['logS']
            out[ep+'_half']=(row['upper90']-row['lower90'])/2.
            out[ep+'_group']=row['calibration_group']
        s=profile['screen74']
        if 'error' not in s:
            out.update(prob10=s['p_ge_10_mg_L'],prob1=s['p_ge_1_mg_L'],prob30=s['p_ge_30_mg_L'],
                       q=s['q'],q_low=s['q_lower90'],q_high=s['q_upper90'],similarity=s['max_tanimoto'])
        else:
            assert s['error']=='screen_no_nitrogen'
        curve=p.endpoint_model.temperatures(profile['water'],[10.,25.,37.,60.])
        out['estimated37']=curve['points'][2]['logS']
        results.append(out)
    if k%192==0:print(tag,k,len(inputs),round(time.perf_counter()-start,1),flush=True)
dur=time.perf_counter()-start
report=dict(load_seconds=init,total_seconds=dur,n=len(results),per_molecule_ms=dur*1000/len(results),results=results)
(cache/f'live-{tag}.json').write_text(json.dumps(report,allow_nan=False,ensure_ascii=False),encoding='utf8')
