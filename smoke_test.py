"""Offline parity checks. Add --full for the slower TabICL path."""
import argparse
from pathlib import Path
import json
from molsol.predict import Predictor

def run(full=False,device='auto'):
    from molsol.common import MODEL_DIR
    graph=Predictor(device=device,continuation='1.3')
    sol=graph.profile('O=c1ccc2ccccc2o1')
    ref13=json.loads((Path(__file__).resolve().parent/'results/example-1.3.json').read_text('utf-8'))
    for ep,r in sol.items():
        if 'error' in r or any(abs(ref13[ep][k]-r[k])>.001 for k in ('logS','lower90','upper90')):
            raise RuntimeError('Unexpected 1.3 result for '+ep)
        print('Graph 1.3',ep,r['logS'],flush=True)
    if graph.predict('CCO.O')['error']!='multiple_fragments':raise RuntimeError('Scope test failed')
    del graph
    if not (MODEL_DIR/'v12/model.json').exists():
        print('Graph-only inference and scope checks passed.')
        return
    sample=json.loads((Path(__file__).resolve().parent/'results/example-1.2.json').read_text('utf-8'))
    m=Predictor(device=device)
    checks=[('fast',-2.0014103),('compact',-1.6199215)]
    if full:checks.append(('precision',sample['logS']))
    for mode,ref in checks:
        result=m.predict('O=c1ccc2ccccc2o1',mode)
        print(mode,result['model_version'],result['device'],result['logS'],flush=True)
        if abs(result['logS']-ref)>.001:raise RuntimeError('Prediction differs from the original checkpoint.')
        if mode=='precision':
            for field in ('parent_logS','lower90','upper90'):
                if abs(result[field]-sample[field])>.001:raise RuntimeError('Mismatch: '+field)
        if not result['lower90']<result['logS']<result['upper90']:raise RuntimeError('Invalid interval')
    if m.predict('CC(=O)[O-].[Na+]')['error']!='multiple_fragments':raise RuntimeError('Scope test failed')
    print('Inference and scope checks passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    args=p.parse_args()
    run(args.full,args.device)
