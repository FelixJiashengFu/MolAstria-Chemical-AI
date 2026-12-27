"""Offline 1.3 multi-endpoint graph inference and same-measurement references."""
import csv
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .common import MODEL_DIR,PRE,load,sha256
from .chemistry import parse,descriptors,bits,NAMES,rdBase
from .platform_utils import recommended_cpu_threads,resolve_device
from .graphs import graph,collate,DMPNN
from .endpoint_nets import TASKS,restore,transform,forward
from .endpoint_kernel import (graph_scores,packed_vectors,similarity,kernel_readout,
                              features_for_trees,boosted)
from .endpoint_math import (ENDPOINTS,LINK,LABELS,signals,compute,top_references)

def _read_csv(file):
    with file.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

class Ensemble:
    """One forward pass for five readouts. Public inference requires calibrated weights."""
    def __init__(self,path,meta,device):
        from catboost import CatBoostRegressor
        if meta['rdkit']!=rdBase.rdkitVersion or meta['features']!=NAMES or tuple(meta['heads'])!=TASKS:
            raise RuntimeError('RDKit or feature mismatch with MolAstria 1.3')
        self.meta=meta
        self.device=device
        self.stats=dict(np.load(path/'norm.npz',allow_pickle=False))
        self.bank=dict(np.load(path/'bank.npz',allow_pickle=False))
        self.pca=dict(np.load(path/'pca.npz',allow_pickle=False))
        self.selected=np.load(path/'selected.npy',allow_pickle=False)
        self.dual=np.load(path/'dual.npy',allow_pickle=False)
        self.refs=packed_vectors(self.bank['b'])
        self.rows=_read_csv(path/'references.csv')
        self.limits=_read_csv(path/'limit-keys.csv')
        if len(self.rows)!=len(self.refs) or len(self.rows)!=meta['n_exact'] or len(self.limits)!=meta['n_limits']:
            raise ValueError('Reference count or alignment mismatch')
        if [TASKS[j] for j in self.bank['task']]!=[row['task'] for row in self.rows]:
            raise ValueError('Unaligned task index')
        self.seen={r['key'] for r in self.rows}|{r['key'] for r in self.limits}
        if len(self.seen)!=meta['n_structures']:raise ValueError('Invalid connectivity count')
        self.masks={};self.scaffolds={};self.keys={}
        for end in ENDPOINTS:
            mask=np.isin(self.bank['task'],LINK[end])
            self.masks[end]=mask
            self.scaffolds[end]={self.rows[i]['scaffold'] for i in np.flatnonzero(mask)}
            self.keys[end]={self.rows[i]['key'] for i in np.flatnonzero(mask)}
        self.networks={name:restore(path/(name+'.pt'),cfg,device) for name,cfg in meta['networks'].items()}
        self.trees=[CatBoostRegressor().load_model(str(path/(name+'.cbm'))) for name in meta['families']['tree']]

    def components(self,x,b,h):
        inp=transform(x,b,h,self.stats)
        d,g,_,prior=inp
        pc=graph_scores(g,self.pca)
        sim=similarity(b,self.refs)
        mu=[];sd=[];domain=[]
        for group,files in self.meta['families'].items():
            if group=='krr':
                mu.append(kernel_readout(d,pc,sim,prior,self.bank,self.dual))
            elif group=='tree':
                z=features_for_trees(d,b,pc,self.selected)
                mu.append(np.mean([boosted(t,z,prior) for t in self.trees],axis=0))
            else:
                estimates=[]
                for name in files:
                    point,scale,logit,_=forward(self.networks[name],inp,self.device)
                    estimates.append(point);sd.append(scale);domain.append(logit)
                mu.append(np.mean(estimates,axis=0))
        return np.stack(mu,1),np.mean(sd,0),np.mean(domain,0),sim

    def readout(self,parts,scaffolds,end,calibrated=True):
        mu,sig,dom,sim=parts
        top=top_references(sim,self.masks[end])
        near=sim[np.arange(len(top)),top[:,0]]
        unseen=np.array([s not in self.scaffolds[end] for s in scaffolds])
        pred,feat,values,mix=signals(mu,sig,dom,near,unseen,self.meta,end)
        out=dict(pred=pred,features=feat,values=values,mix=mix,top=top,near=near,unseen=unseen)
        if calibrated:
            out['scale'],out['half'],out['stratum'],out['n']=compute(feat,end,mix,self.meta)
            if not np.isfinite(pred).all() or not np.isfinite(out['half']).all() or (out['half']<=0).any():
                raise RuntimeError('Non-finite solubility output')
        return out

    def neighbors(self,sim,idx):
        rows=[]
        for t in idx:
            ref=self.rows[t]
            raw=ref['lines']
            line=raw.split('|')[0]
            row=dict(smiles=ref['smiles'],logS=float(ref['logS']),source=ref['source'],
                     tanimoto=float(sim[t]),line=int(line) if line.isdigit() else line,
                     reference_ids=raw,endpoint='auto' if ref['task']=='solution' else ref['task'],
                     measurement=ref['task'])
            if ref['source']=='ChEMBL 37':
                row.update(activity_ids=raw,assays=ref['assays'],pH=ref['ph'] or None)
            if ref['unit_review']=='1':row['unit_review']=True
            rows.append(row)
        return rows

class EndpointPredictor:
    """Local graph-only estimates. For a complete profile, encode once and read all endpoints."""
    version='1.3'
    available=ENDPOINTS
    def __init__(self,device='auto'):
        path=MODEL_DIR/'v13'
        if not (path/'model.json').is_file():raise FileNotFoundError('Missing 1.3 weights. Open the extracted 1.3 package.')
        self.threads=recommended_cpu_threads()
        torch.set_num_threads(self.threads)
        self.device,self.tabicl_device=resolve_device(device)
        meta=load(path/'model.json')
        if meta.get('version')!='1.3' or set(meta['quantiles'])!=set(ENDPOINTS):raise ValueError('Uncalibrated model')
        for name,expected in meta['sha256'].items():
            f=path/name
            if Path(name).name!=name or not f.is_file() or sha256(f)!=expected:raise ValueError('Damaged 1.3 file: '+name)
        self.model=Ensemble(path,meta,self.device)
        self.encoder=DMPNN.foundation().to(self.device).eval()

    def _batch(self,smiles,ends):
        from .predict import limitations,ERRORS
        rows=[{} for _ in smiles]
        entries=[]
        for idx,s in enumerate(smiles):
            try:
                m,sm,key,sc=parse(s)
                d=descriptors(m)
                if not np.isfinite(d).all():raise ValueError('descriptor_failure')
                entries.append((idx,sm,key,sc,d,bits(m),graph(m)))
            except (ValueError,OverflowError,RuntimeError) as exc:
                code=str(exc) if str(exc) in ERRORS else 'descriptor_failure'
                rows[idx]={end:dict(input=str(s),error=code,message=ERRORS[code],endpoint=end,model_version=self.version,mode='graph') for end in ends}
        if not entries:return rows
        ids,smis,keys,scaffolds,d,b,gs=zip(*entries)
        x,b=np.stack(d),np.stack(b)
        model=self.model
        with torch.inference_mode(),threadpool_limits(limits=self.threads):
            h=self.encoder(collate(gs,self.device)).cpu().numpy()
            parts=model.components(x,b,h) if ends!=('screen74',) else None
            extra={}
            if hasattr(self,'revision_readouts'):
                extra=self.revision_readouts(x,b,h,parts,scaffolds,ends,keys,smis,[str(smiles[j]) for j in ids])
            for end in ends:
                if end=='screen74':
                    for k,j in enumerate(ids):rows[j][end]=extra['screen74'][k]
                    continue
                out=extra[end] if end in extra else model.readout(parts,scaffolds,end)
                for k,j in enumerate(ids):
                    y,half=float(out['pred'][k]),float(out['half'][k])
                    mw=float(x[k,NAMES.index('MolWt')])
                    sim=float(out['near'][k])
                    used=keys[k] in model.seen
                    same=keys[k] in model.keys[end]
                    known=not bool(out['unseen'][k])
                    nb=model.neighbors(parts[-1][k],out['top'][k])
                    warn=limitations(x[k],sim,used,known,half,'graph')
                    if used and not same:warn.append('所选终点没有相同连接结构的精确实测值。')
                    if end=='intrinsic':warn.append('估计未电离形态的本征溶解度 S₀。对超出本征样本范围的结构请优先实测。')
                    if end=='buffer':warn.append('参考条件接近中性，未指定具体缓冲液或精确 pH。')
                    if end=='kinetic':warn.append('动力学结果受测量时间和方法影响，不能直接代替平衡溶解度。')
                    if end=='auto':warn.append('综合水相合并多种测量条件。已知实验类型时请查看对应终点。')
                    if end=='literature':warn.append('实验选项。文献未明确标注缓冲条件。历史留出集误差高于 1.3 综合模式，请对照查看。')
                    if end=='water':warn.append('常规水相参考数据的实验条件不完全一致。')
                    if out['scale'][k]>model.meta['risk'][end]:warn.append('误差尺度高于同类开发样本的第 80 百分位。')
                    if y+half>np.log10(1500/mw):warn.append('区间上界对应极高浓度，勿直接用于配液。')
                    if any(v.get('unit_review') for v in nb):warn.append('近邻表含需复核单位的极高浓度值。')
                    if not -60<y<30:raise RuntimeError('Structure far outside model domain')
                    rows[j][end]=dict(input=str(smiles[j]),canonical=smis[k],model_version=self.version,device=self.device,
                        mode='graph',endpoint=end,endpoint_label=LABELS[end],logS=y,molar_mass=mw,
                        lower90=y-half,upper90=y+half,mol_L=10.**y,mg_L=10.**y*mw*1000,
                        max_tanimoto=sim,in_training=used,in_endpoint_fit=same,scaffold=scaffolds[k],
                        known_scaffold=known,calibration_group=end+'/'+out['stratum'][k],calibration_n=int(out['n'][k]),
                        forcefield=None,conformer_seed=None,neighbors=nb,warnings=warn,
                        error_scale=float(out['scale'][k]),model_spread=float(out['features'][k,2]),
                        components={name:float(v) for name,v in zip(model.meta['families'],out['values'][k])},
                        task_weights={name:float(v) for name,v in zip(TASKS,out['mix'][k]) if v>0.})
                    if 'previous' in out:
                        rows[j][end].update(parent_logS=float(out['previous'][k]),transfer_weight=float(out['gain'][k]),
                            transfer_shift=float(out['kernel_shift'][k]),transfer_estimate=float(out['secondary'][k]))
                        if end=='auto':
                            warn.append('综合权重来自训练数据的条件分布，不能推断实际缓冲液或 pH。')
        return rows

    def predict_profiles(self,smiles,endpoints=None):
        ends=tuple(self.available if endpoints is None else endpoints)
        options=self.available+(('screen74',) if self.version=='1.4' else ())
        if not ends or any(end not in options for end in ends) or len(set(ends))!=len(ends):
            raise ValueError('Expected distinct endpoints from '+', '.join(options))
        if isinstance(smiles,str):raise TypeError('predict_profiles accepts an iterable of SMILES. Use profile for one molecule.')
        smiles=list(smiles)
        return [row for i in range(0,len(smiles),64) for row in self._batch(smiles[i:i+64],ends)]

    def profile(self,smiles):
        return self.predict_profiles([smiles])[0]
    def predict_many(self,smiles,endpoint='auto'):
        return [d[endpoint] for d in self.predict_profiles(smiles,(endpoint,))]
    def predict(self,smiles,endpoint='auto'):
        return self.predict_many([smiles],endpoint)[0]
