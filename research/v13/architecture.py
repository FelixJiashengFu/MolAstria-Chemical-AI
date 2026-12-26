"""Aggregate dimensions and training settings without disclosing holdout rows."""
from summary_data import *
def main():
    work=BASE/'candidates'
    nets=[]
    def record(name):return json.loads((work/name).read_text(encoding='utf8'))
    for f in sorted(work.glob('*.pt')):
        x=record(f.with_suffix('.json').name)
        nets.append(dict(tag=f.stem,trainable=x['nparams'],epochs=len(x['history']),best_epoch=x['best']['epoch'],
            n_train=x['n_train'],dev_score=x['best']['score'],**x['study']))
    trees=[]
    for tag in ('tree6','tree7'):
        x=record(tag+'x.json')
        trees.append(dict(name=tag,old_trees=x['prefix'],new_trees=x['best']['trees'],prefix_delta=x['prefix_delta'],
                      dev_before=x['search'][0]['score'],dev_after=x['best']['score']))
    info=load('choices.json')
    report=dict(version='1.3',fit_structures=info['n_structures'],training_rows=info['n_samples'],
       exact=info['n_exact'],bounds=info['n_limits'],rdkit=info['rdkit'],descriptor_count=len(info['features']),
       fingerprint=2048,graph=2048,pcs=160,readout_params=sum(n['trainable'] for n in nets),
       neural=nets,catboost=trees,task_order=info['heads'],groups=info['families'],task_weights=info['weights'],
       intercepts=info['bias'],route=info['route'],kernel_coefficients=[18241,5],
       lab_tree_count=load('physical-dev.json')['trees'],fit_calibration=load('calibration.json'),
       holdout_inference=load('parity.json') if (RES/'parity.json').exists() else None)
    save(PUB/'networks.csv',nets)
    (PUB/'architecture.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
