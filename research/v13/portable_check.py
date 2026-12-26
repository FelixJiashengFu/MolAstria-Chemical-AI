"""Check graph-array forecasts, uncertainty, local calibration and lab inputs against the saved scores."""
from pathlib import Path
import sys,os,importlib.util,collections,csv,json,time
import numpy as np
from molsol.predict import Predictor
from molsol.assisted import LabPredictor
from molsol.local_calibration import LocalCalibration
ROOT=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    for k in ['torch','catboost','tensorflow','onnxruntime']:assert importlib.util.find_spec(k) is None
    rng=np.random.default_rng(913)
    df=read(ROOT/'results/final-paired.csv')
    panels=collections.defaultdict(list)
    for r in df:panels[r['panel']].append(r)
    chosen=[]
    full='--full' in sys.argv
    for tag,rows in sorted(panels.items()):
        chosen.extend(rows if full else rng.choice(rows,min(45,len(rows)),replace=False).tolist())
    chem=read(ROOT/'results/qdb-results.csv')
    for r in chem:r.update(endpoint='intrinsic',v13=r['logS'],half13=float(r['upper90'])-float(r['logS']),panel='qdb',idx=-1)
    chosen.extend(chem)
    lab={r['idx']:r for r in read(ROOT/'results/lab-assisted.csv')}
    start=time.monotonic()
    model=Predictor('cpu','1.3')
    phys=LabPredictor()
    setup=time.monotonic()-start
    print('Loaded in',round(setup,3),'s','cases',len(chosen),flush=True)
    errors=[];assisted=[];all_views=[];checked=[]
    for k in range(0,len(chosen),24):
        batch=chosen[k:k+24]
        z=model.predict_profiles([r['smiles'] for r in batch])
        for r,p in zip(batch,z):
            a=p[r['endpoint']]
            assert 'error' not in a and not a['in_training']
            errors.append([abs(a['logS']-float(r['v13'])),abs(a['upper90']-a['logS']-float(r['half13']))])
            if r['panel']!='qdb':
                for end,o in p.items():
                    center=o.get('intrinsic_direct_logS',o['logS'])
                    upper=o.get('intrinsic_direct_upper90',o['upper90'])
                    all_views.append([abs(center-float(r[end])),abs(upper-center-float(r[end+'_half']))])
            checked.append([r['panel'],r['idx'],r['key'],a['logS'],a['lower90'],a['upper90'],errors[-1][0],errors[-1][1]])
            if r['panel']=='aq_cbio':
                d=lab[r['idx']]
                labp=phys.estimate(a,mp_c=d['mp_C'],logp=d['neutral_logP'])
                assisted.append(abs(labp['assisted_logS']-float(d['assisted'])))
        if not k%600:print('Checked',k+len(batch),round(time.monotonic()-start,1),np.max(errors,axis=0),flush=True)
    et=time.monotonic()-start-setup
    adjust=LocalCalibration.from_csv(ROOT/'cache/lab-references.csv',model,'buffer')
    ref=json.loads((ROOT/'cache/lab-check.json').read_text())
    test=read(ROOT/'cache/lab-queries.csv')
    res=model.predict_many([r['SMILES'] for r in test],endpoint='buffer')
    delta=max(abs(adjust.apply(r)['local_logS']-v) for r,v in zip(res,ref['calibrated']))
    info=dict(n=len(chosen),n_panels=len(panels)+1,load_s=setup,elapsed_s=et,max_point=float(np.max(errors,axis=0)[0]),
              max_radius=float(np.max(errors,axis=0)[1]),max_assisted=max(assisted),max_local=delta)
    info.update(checked_outputs=len(all_views),max_all_views=float(np.max(all_views)),
                count_above_001=int(np.sum(np.max(errors,axis=1)>.001)),n_assisted=len(assisted))
    print(info,flush=True)
    if full:
        with (ROOT/'results/portable-full.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['panel','idx','key','logS','lower90','upper90','point_diff','width_diff']);w.writerows(checked)
    (ROOT/'results'/('portable-full.json' if full else 'portable.json')).write_text(json.dumps(info,indent=2))
    assert np.max(errors)<.001 and max(assisted)<.001 and delta<.001
if __name__=='__main__':main()
