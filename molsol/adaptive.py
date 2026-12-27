"""Transfer a paired aqueous-to-S0 difference with an explicit structural support flag."""
import numpy as np
from .chemistry import NAMES,parse,descriptors
from .common import MODEL_DIR,load,sha256
from .endpoint_math import sigmoid
from .endpoints import EndpointPredictor as DirectPredictor

def paired_transfer(x,auto,direct,scale,state):
    v=(x-np.array(state['mean']))/np.array(state['sd'])
    v=v.clip(-5,5)
    v=np.column_stack((np.ones(len(x)),v))
    weight=sigmoid(v@np.array(state['domain']))
    correction=(v@np.array(state['delta'])).clip(-1,1)
    proxy=auto+correction
    pred=weight*direct+(1-weight)*proxy
    # Increase uncertainty at the transition; the calibration scores set the actual multiplier.
    updated=np.hypot(scale,.35*np.sqrt(1.-weight)*np.abs(proxy-direct))
    return pred,updated,weight,proxy,correction

class EndpointPredictor(DirectPredictor):
    def __init__(self,device='auto'):
        super().__init__(device)
        p=MODEL_DIR/'v13'/'support.json'
        self.guard=load(p)
        if self.guard['parent']!=sha256(p.with_name('model.json')) or self.guard['features']!=NAMES:
            raise ValueError('Invalid S0 transfer state')

    def _batch(self,smiles,ends):
        requested=tuple(ends)
        complete=ends+('auto',) if 'intrinsic' in ends and 'auto' not in ends else ends
        result=super()._batch(smiles,complete)
        idx=[i for i,r in enumerate(result) if 'intrinsic' in r and 'error' not in r['intrinsic']]
        if idx:
            rs=[result[i]['intrinsic'] for i in idx]
            x=np.stack([descriptors(parse(r['canonical'])[0]) for r in rs])
            # The paired S0 model was fit against the unchanged 1.3 automatic estimate.
            a=np.array([result[i]['auto'].get('parent_logS',result[i]['auto']['logS']) for i in idx])
            d=np.array([r['logS'] for r in rs])
            s=np.array([r['error_scale'] for r in rs])
            pred,scale,weight,proxy,change=paired_transfer(x,a,d,s,self.guard)
            for k,r in enumerate(rs):
                r.update(intrinsic_direct_logS=float(d[k]),intrinsic_direct_lower90=r['lower90'],
                         intrinsic_direct_upper90=r['upper90'],intrinsic_support=float(weight[k]),
                         intrinsic_transfer_logS=float(proxy[k]),paired_offset=float(change[k]),
                         intrinsic_method='support_blend' if self.guard['enabled'] else 'direct')
                warning=[]
                if weight[k]<.5:
                    warning.append('本征参考结构不足，跨终点估计占比较高，请优先实测 S₀。' if self.guard['enabled'] else
                                   '本征参考结构不足，大分子可能显著低估，请优先实测 S₀。')
                elif self.guard['enabled']:
                    warning.append('本征估计结合专用模型与配对水相校正。')
                if self.guard['enabled']:
                    y=float(pred[k]);q=self.guard['calibration']
                    half=float(q['selected']*scale[k])
                    r.update(logS=y,lower90=y-half,upper90=y+half,error_scale=float(scale[k]),
                        mol_L=10.**y,mg_L=10.**y*r['molar_mass']*1000,
                        calibration_group='intrinsic/paired',calibration_n=q['n'])
                    r['direct_components']=r.pop('components')
                    r['components']={'intrinsic_direct':float(d[k]),'paired_transfer':float(proxy[k])}
                    r['task_weights']={'intrinsic_direct':float(weight[k]),'paired_transfer':float(1-weight[k])}
                    r['warnings']=[t for t in r['warnings'] if not t.startswith(('区间单侧','区间上界','误差尺度','估计未电离'))]
                    if half>2:warning.append('区间单侧超过两个数量级，仅供粗筛。')
                    if scale[k]>self.guard['risk_cut']:warning.append('预期误差较大，建议实测。')
                    if y+half>np.log10(1500/r['molar_mass']):warning.append('区间上界对应极高浓度，勿直接用于配液。')
                r['warnings']=warning+r['warnings']
        return [{ep:r[ep] for ep in requested} for r in result]
