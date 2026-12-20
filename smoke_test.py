"""Local numerical parity check with no Hub or web access required."""
from pathlib import Path
import json
from molsol.predict import Predictor

def run():
    sample=json.loads((Path(__file__).resolve().parent/'.models/results/example.json').read_text('utf-8'))
    m=Predictor()
    for mode,ref in [('precision',sample['logS']),('fast',-2.0014103)]:
        result=m.predict('O=c1ccc2ccccc2o1',mode)
        print(mode,result['model_version'],result['device'],result['logS'],flush=True)
        if abs(result['logS']-ref)>.001:raise RuntimeError('Prediction differs from the original checkpoint.')
    if m.predict('CC(=O)[O-].[Na+]')['error']!='multiple_fragments':raise RuntimeError('Scope test failed')
    print('Inference and scope checks passed.')

if __name__=='__main__':run()
