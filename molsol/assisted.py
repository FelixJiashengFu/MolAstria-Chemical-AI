"""Optional lab-assisted S0 model. Keep it distinct from structure-only benchmarks."""
import math
import numpy as np
from .chemistry import parse,descriptors,NAMES
from .common import MODEL_DIR,sha256,load
from .scenario import _finite
VIEWS=('gse','linear','tree','intrinsic_direct','paired')
COLS=('MolWt','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds','aromatic_fraction',
      'NumAromaticRings','FractionCSP3','amide','amine','COOH','alcohol','aza','phenol',
      'atoms_per_symmetry_class','ring_fraction','max_aromatic_system','nO','nN')
def check_inputs(mp_c,logp):
    mp=_finite(mp_c,'Melting point')
    lp=_finite(logp,'Neutral logP')
    if not -273.15<mp<=800 or not -15<=lp<=20:raise ValueError('请核对熔点（℃）和中性 logP 输入范围。')
    return mp,lp
def gse(mp,lp):
    return .5-.01*np.maximum(np.asarray(mp)-25.,0.)-np.asarray(lp)
def inputs(x,mp,lp):
    # mp (degrees Celsius) and neutral logP must come from the caller.
    term=(np.maximum(mp,25.)-25.)/100.
    dlp=lp-x[:,NAMES.index('MolLogP')]
    return np.column_stack((term,lp,dlp,x[:,[NAMES.index(k) for k in COLS]]))
def lab_fit(a,graph,t,params):
    norm=((a-np.array(params['mean']))/np.array(params['sd'])).clip(-4.,4.)
    base=.5-a[:,0]-a[:,1]
    linear=base+np.column_stack([np.ones(len(a)),norm])@np.array(params['beta'])
    tree=base+t.predict(a,thread_count=3)
    stack=np.column_stack([base,linear,tree,graph])
    y=stack@np.asarray(params['weights'])
    scale=.42+.45*np.std(stack,1)
    return y,scale,stack

class LabPredictor:
    def __init__(self):
        from catboost import CatBoostRegressor
        p=MODEL_DIR/'v13'
        self.meta=load(p/'assisted.json')
        if self.meta['parent']!=sha256(p/'support.json') or self.meta['tree']!=sha256(p/'assisted.cbm'):
            raise ValueError('Inconsistent lab-input model')
        self.tree=CatBoostRegressor().load_model(str(p/'assisted.cbm'))
    def estimate(self,row,*,mp_c,logp):
        if row.get('endpoint')!='intrinsic' or row.get('intrinsic_method')!='support_blend' or 'error' in row:
            raise ValueError('请先取得 1.3 本征溶解度预测。')
        mp,lp=check_inputs(mp_c,logp)
        x=descriptors(parse(row['canonical'])[0])[None,:]
        a=inputs(x,np.array([mp]),np.array([lp]))
        graph=np.array([[row['intrinsic_direct_logS'],row['logS']]])
        pred,s,stack=lab_fit(a,graph,self.tree,self.meta)
        val=float(pred[0]);width=float(s[0]*self.meta['calibration']['selected'])
        notes=['需要独立的熔点和中性辛醇/水 logP，不能用特定 pH 的 logD 替代。']
        for key,name,v in [('mp','熔点',mp),('logp','logP',lp)]:
            lo,hi=self.meta['ranges'][key]
            if not lo<=v<=hi:notes.append(name+' 超出训练数值范围，属于外推。')
        if val+width>math.log10(1500/row['molar_mass']):notes.append('区间上界过高，请核对物性与实验条件。')
        return dict(melting_point_C=mp,neutral_logP=lp,gse_logS=float(stack[0,0]),assisted_logS=val,
                    assisted_lower90=val-width,assisted_upper90=val+width,assisted_mg_L=10.**val*row['molar_mass']*1e3,
                    input_model='SolCbio3-assisted',calibration_n=self.meta['calibration']['n'],notes=notes)
