"""After candidate selection and before test access, train six matched fresh-initialization controls.
These controls only enter the audit. They are not used in scoring, calibration or model choice.
"""
from base14 import *
import learn14 as first
import distribution_fit as second
from molsol.endpoint_nets import Head
from torch import nn
from unittest.mock import patch
import torch,gc
from threadpoolctl import threadpool_limits
OUT=BASE/'controls'
class Fresh(first.Extension):
    config={}
    def __init__(self,tag):
        assert tag is None
        nn.Module.__init__(self)
        self.cfg=Fresh.config
        self.parent=Head(**self.cfg)
        self.readout=nn.Linear(128,4)
        with torch.no_grad():self.readout.bias.copy_(torch.tensor([.90,1.7,.4,.4]))
class FreshDistribution(second.Distribution):
    def __init__(self,tag):
        Fresh.__init__(self,None)
        old=dict(np.load(OUT/(tag+'.npz'),allow_pickle=False))
        missing,extra=self.load_state_dict({k:torch.from_numpy(v) for k,v in old.items()},strict=False)
        assert not extra and all(k.split('.')[1] in ('scale','domain','aux') for k in missing)
        self.mass=nn.Linear(128,len(second.GRID))
        with torch.no_grad():
            self.mass.bias.fill_(-.5);self.mass.bias[0]=1.55;self.mass.bias[-1]=2.65
def main():
    check('inputs');check('choice');check('calibration')
    if (RES/'final.lock.json').exists():raise RuntimeError('Test phase started')
    OUT.mkdir(exist_ok=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.23)
    torch.set_num_threads(2)
    stats=dict(np.load(V13/'norm.npz'))
    rows=assay_rows('fit');dev=assay_rows('dev')
    labels=assay_labels(rows)
    a=first.block_arrays(rows,stats,device);v=first.block_arrays(dev,stats,device)
    old=history('fit');od=history('dev')
    o=first.block_arrays(old,stats,device,True);ov=first.block_arrays(od,stats,device,True)
    banks=(a,o,v,ov)
    sets=(first.cuda_args(labels,device),first.olddata(old,device),(assay_labels(dev),od))
    # Reuse the locked training loops with isolated output and identical parameter schedules.
    # Only the starting state of the shared backbone changes. We do not load validation/test outcomes.
    records=[]
    for name in load(RES/'configuration.json')['continued']:
        law,kind,seed=name.split('-')
        parent=kind+'-'+seed
        info=load(TRIAL/(parent+'.json'))
        Fresh.config=info['architecture']
        config={kind:(None,*first.RUNS[kind][1:])}
        with patch.object(first,'TRIAL',OUT),patch.object(first,'RUNS',config),patch.object(first,'Extension',Fresh):
            first.train(kind,int(seed),device,banks,sets,info['epochs'])
        with patch.object(first,'TRIAL',OUT),patch.object(second,'TRIAL',OUT),patch.object(second,'Distribution',FreshDistribution):
            second.fit(parent,int(law[-1]),banks,sets,device)
        base=load(OUT/(parent+'.json'));fresh=load(OUT/(name+'.json'))
        assert base['parent'] is None and fresh['architecture']==info['architecture']
        assert fresh['source_hash']==sha(OUT/(parent+'.npz'))
        records.append(dict(id=name,origin=info['parent'],warm=sha(TRIAL/(name+'.npz')),cold=sha(OUT/(name+'.npz')),
                    initial_epoch=base['best']['epoch'],final_epoch=fresh['best']['epoch'],training_seed=int(seed)))
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    write(RES/'matched.csv',records)
    print('Matched controls',len(records),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
