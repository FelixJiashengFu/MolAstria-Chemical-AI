"""Ephemeral, endpoint-specific calibration against the user's own experimental series."""
import csv,hashlib,math
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from .common import MODEL_DIR
from .chemistry import parse
from .endpoint_catalog import ENDPOINTS,ENDPOINTS14
from .scenario import screening_target
DOMAIN='MolAstria-S13-local/'
def digest(k):
    return hashlib.sha256((DOMAIN+k).encode('utf8')).hexdigest()
def identity(smiles,enum):
    m,s,key,sc=parse(smiles)
    with rdBase.BlockLogs():
        Chem.RemoveStereochemistry(m)
        taut=Chem.MolToSmiles(enum.Canonicalize(m))
    return key,taut

def read_measurements(path,endpoint):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        stream=csv.DictReader(f)
        cols=[k.strip().lower() for k in (stream.fieldnames or [])]
        if len(set(cols))!=len(cols) or 'smiles' not in cols or 'observed_logs' not in cols:
            raise ValueError('实测表必须含 SMILES 和 observed_logS 两列。单位为 log₁₀(mol/L)，请勿使用预测表。')
        stream.fieldnames=cols
        rows=[]
        for i,r in enumerate(stream,2):
            if None in r:raise ValueError(f'实测表第 {i} 行多出单元格。')
            if 'endpoint' in cols and str(r['endpoint'] or '').strip().lower()!=endpoint:
                raise ValueError(f'实测表第 {i} 行测量类型与 {endpoint} 不一致。')
            try:y=float(r['observed_logs'])
            except (ValueError,TypeError):raise ValueError(f'第 {i} 行实测 logS 无效。') from None
            if not math.isfinite(y) or not -60<y<30:raise ValueError(f'第 {i} 行实测 logS 异常，请核对单位。')
            rows.append((str(r['smiles'] or ''),y))
    return rows

def fit_parameters(keys,base,radius,y):
    """A fixed split for a robust offset followed by held-out interval calibration."""
    n=len(keys)
    if n<12:raise ValueError('至少需要 12 个不同结构，含至少 9 个单独用于区间校准的分子。')
    if n!=len(set(keys)):raise ValueError('实测表包含重复连接结构。')
    base,radius,y=(np.asarray(z,dtype=float) for z in (base,radius,y))
    if any(z.shape!=(n,) or not np.all(np.isfinite(z)) for z in (base,radius,y)) or np.any(radius<=0):
        raise ValueError('Invalid calibration measurements or model intervals.')
    order=np.argsort([digest('split/'+k) for k in keys],kind='stable')
    split=min(n-9,n//3)
    shifts=order[:split]
    scale=order[split:]
    # A small-sample offset is shrunk toward zero. Scale rows do not fit the offset.
    offset=float(np.median((y-base)[shifts])*split/(split+6))
    ratio=np.abs(y-base-offset)[scale]/radius[scale]
    rank=math.ceil(.9*(len(scale)+1))
    multiplier=float(np.partition(ratio,rank-1)[rank-1])
    return dict(offset=offset,multiplier=multiplier,n_offset=len(shifts),n_interval=len(scale),quantile_rank=rank)

class LocalCalibration:
    """Lives in memory only. Model files, original estimates and assay labels stay untouched."""
    def __init__(self,endpoint,keys,tauts,params):
        self.endpoint=endpoint
        self.keys=frozenset(keys)
        self.tauts=frozenset(tauts)
        self.params=params
    @classmethod
    def from_csv(cls,path,model,endpoint):
        valid={'1.3':ENDPOINTS,'1.4':ENDPOINTS14}
        if endpoint not in valid.get(model.version,()):raise ValueError('请选择一个可校准的 logS 测量类型。')
        rows=read_measurements(path,endpoint)
        if len(rows)<12:raise ValueError('请提供至少 12 个不同结构的同类实测 logS。')
        reserved=set((MODEL_DIR/'v13'/'calibration-exclusions.txt').read_text('ascii').splitlines())
        if model.version=='1.4':
            reserved.update((MODEL_DIR/'v14'/'calibration-exclusions.txt').read_text('ascii').splitlines())
        keys=set();tauts=set();ids=[];enum=rdMolStandardize.TautomerEnumerator()
        for i,(s,_) in enumerate(rows,2):
            try:key,taut=identity(s,enum)
            except (ValueError,RuntimeError,OverflowError) as e:raise ValueError(f'实测表第 {i} 行结构无效。') from e
            if key in keys or taut in tauts:raise ValueError(f'第 {i} 行与其他实测结构重复，含互变异构体。')
            if digest('key/'+key) in reserved or digest('taut/'+taut) in reserved:
                raise ValueError(f'第 {i} 行与原模型的拟合、开发或校准记录重合。')
            keys.add(key);tauts.add(taut);ids.append(key)
        base=[];half=[];y=[]
        for i in range(0,len(rows),64):
            chunk=rows[i:i+64]
            estimates=model.predict_many([s for s,_ in chunk],endpoint=endpoint)
            for j,(r,(_,val)) in enumerate(zip(estimates,chunk,strict=True),i+2):
                if 'error' in r or r['in_training']:raise ValueError(f'第 {j} 行不可用于校准，请检查结构或训练集重合。')
                base.append(r['logS']);half.append((r['upper90']-r['lower90'])/2);y.append(val)
        item=cls(endpoint,keys,tauts,fit_parameters(ids,base,half,y))
        item.version=model.version
        return item
    def apply(self,row):
        if 'error' in row:return row
        if row['model_version']!=getattr(self,'version','1.3') or row.get('endpoint')!=self.endpoint:raise ValueError('当前终点与实测表不一致。')
        r=dict(row,warnings=list(row['warnings']))
        key,taut=identity(r['canonical'],rdMolStandardize.TautomerEnumerator())
        if key in self.keys or taut in self.tauts:
            r.update(local_status='overlap')
            r['warnings'].append('当前分子与本地校准表重合，仅保留原预测。')
            return r
        p=self.params
        pred=r['logS']+p['offset']
        half=(r['upper90']-r['lower90'])*.5*p['multiplier']
        r.update(local_status='applied',local_logS=pred,local_lower90=pred-half,local_upper90=pred+half,
                 local_n_offset=p['n_offset'],local_n_interval=p['n_interval'],local_offset=p['offset'],
                 local_width_factor=p['multiplier'])
        if 'target_mg_L' in r:
            r['local_interval_vs_target']=screening_target(dict(r,lower90=pred-half,upper90=pred+half),r['target_mg_L'])['interval_vs_target']
        if p['n_interval']<30:r['warnings'].append('本地区间校准数据较少，分位数不稳定。')
        if p['multiplier']==0:r['warnings'].append('校准残差全为零或接近零，请检查实测表是否混入预测值。')
        if r.get('in_training'):r['warnings'].append('待测结构见于原拟合集，不能据此验证本地覆盖率。')
        return r
