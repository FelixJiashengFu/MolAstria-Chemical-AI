"""Check deployment with raw SMILES on CPU and CUDA; saved example must use the final model."""
from data import *
from molsol.predict import Predictor
from molsol.endpoint_catalog import ENDPOINTS
import time,sys,statistics,gc
from molsol.cli import write_csv,read_csv
import torch
def main(stage):
    inputs=read_csv(APP/'examples.csv')
    sim=[s for i,s in inputs]
    metrics={}
    old=None
    for device in ('cpu','cuda') if torch.cuda.is_available() else ('cpu',):
        st=time.perf_counter()
        model=Predictor(device=device,continuation='1.3')
        rows=model.predict_profiles(sim)
        cold=time.perf_counter()-st
        times=[]
        for _ in range(4):
            st=time.perf_counter()
            reps=model.predict_profiles(sim)
            times.append(time.perf_counter()-st)
        data=np.array([[[r[ep][k] for k in ['logS','lower90','upper90']] for ep in ENDPOINTS] for r in rows])
        if old is not None:np.testing.assert_allclose(data,old,atol=.001,rtol=.00001)
        if device=='cpu':
            old=data
            dump(APP/'results/example-1.3.json',rows[0])
            dump(OUT/(stage+'-examples.json'),rows)
        single=model.predict(sim[0],endpoint='intrinsic')
        assert abs(single['logS']-rows[0]['intrinsic']['logS'])<.0001
        assert all(r[e]['lower90']<r[e]['logS']<r[e]['upper90'] and len(r[e]['neighbors'])==3 for r in rows for e in ENDPOINTS)
        stats=dict(cold=cold,seconds_per_six=statistics.median(times),times=times,
                   max_vs_cpu=abs(data-old).max(),coumarin=dict(zip(ENDPOINTS,data[0,:,0])))
        print(device,stats)
        metrics[device]=stats
        del model
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    dump(OUT/(stage+'-live.json'),metrics)
if __name__=='__main__':main(sys.argv[1])
