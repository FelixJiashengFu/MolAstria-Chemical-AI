"""Predict every new QDB.257 molecule before opening QsarDB's endpoint values."""
from data import *
from molsol.adaptive import EndpointPredictor
from molsol.predict import Predictor
import gc,torch
def main():
    check('model');check('decisions');check('support-decision');check('support')
    q=tab(C/'qdb-new.csv')
    catalog=index()
    assert set(q.key).isdisjoint(catalog.key) and set(q.taut).isdisjoint(catalog.taut) and len(q)==43
    model=EndpointPredictor('cpu')
    results=model.predict_many(q.smiles.tolist(),'intrinsic')
    assert all('error' not in r for r in results)
    for col in ['logS','lower90','upper90','intrinsic_direct_logS','intrinsic_direct_lower90','intrinsic_direct_upper90',
                'intrinsic_support','intrinsic_transfer_logS','paired_offset','max_tanimoto']:
        q[col]=[r[col] for r in results]
    del model
    gc.collect()
    print('1.3 forecasts',len(q),flush=True)
    m=Predictor('cuda' if torch.cuda.is_available() else 'cpu','1.2')
    rows=m.predict_many(q.smiles.tolist(),'precision')
    for field,name in [('logS','v12'),('lower90','lower12'),('upper90','upper12')]:
        q[name]=[v.get(field,np.nan) for v in rows]
    q['error12']=[v.get('error','') for v in rows]
    print('1.2 forecasts',np.isfinite(q.v12).sum(),flush=True)
    q.to_csv(C/'qdb_predictions.csv',index=False)
    seal('qdb-predictions',[C/'qdb_predictions.csv',BASE/'qdb_predict.py',BASE/'external_index.py',OUT/'support.lock.json'])
if __name__=='__main__':main()
