"""Offline inference, shared by the command line, the desktop app and batch tests."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import csv, functools
import numpy as np
from .common import *
from .chemistry import NAMES,parse,bits,descriptors,rdBase
from .kernel import tanimoto,prior,predict_krr
from .stack import predict_stack

ERRORS={
 'invalid_smiles':'无法解析结构，请提供单个有效 SMILES。',
 'multiple_fragments':'不支持盐、溶剂复合物或混合物，请勿自动去盐。',
 'net_charge':'模型只接受净电荷为 0 的分子。请核对实际实验中的离子形式。',
 'element_scope':'需要含碳有机物，支持 H、B、C、N、O、F、Si、P、S、Cl、Br、I。',
 'size_scope':'模型支持 3 至 70 个重原子。',
 'isotope_or_radical':'不支持同位素标记或自由基。',
 'unsupported_bond':'不支持此类化学键。',
 'descriptor_failure':'无法计算有效的分子描述符。',
 'inchi_failure':'无法计算分子的标准连通性标识。',
 '3d_failed':'三维构象生成或优化失败，请改用快速模式。'
}

def archive(name):
    with np.load(ART/(name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def limitations(x,sim,key_in_fit,seen_scaffold,half,mode):
    alerts=[]
    if key_in_fit:alerts.append('训练集中有相同连通性，不能作为独立验证。')
    if sim>.99999 and not key_in_fit:alerts.append('指纹完全相同，但分子连通性不同。')
    if sim<.3:alerts.append('训练集中缺少近似结构，请优先做实验验证。')
    if not seen_scaffold:alerts.append('训练集没有该环骨架。')
    if any(x[NAMES.index(n)]>0 for n in ['COOH','sulfonic','amine','aza','aniline','phenol']):
        alerts.append('存在可能受 pH 影响的官能团，需核对实际电离状态。')
    if half>2:alerts.append('区间单侧超过两个数量级，仅供粗筛。')
    if x[NAMES.index('MolWt')]>550:alerts.append('分子较大，需留意构象和晶型影响。')
    return alerts

class Predictor:
    def __init__(self,device='auto',continuation=True):
        import torch
        if not (ART/'model.json').is_file():
            raise FileNotFoundError('Run python download_model.py from the project directory first.')
        self.meta=load(ART/'model.json')
        if self.meta['features']!=NAMES or self.meta['rdkit']!=rdBase.rdkitVersion:
            raise RuntimeError('RDKit feature version mismatch. Use the pinned environment.')
        torch.set_num_threads(5)
        if device=='auto':
            device='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>4*2**30 else 'cpu'
        if device=='cuda':
            if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
            torch.cuda.set_per_process_memory_fraction(.64)
        self.device=device
        self._resources={}
        with open(ART/'training_index.csv',encoding='utf-8') as f:
            self.index=list(csv.DictReader(f))
        self.seen_keys={r['key'] for r in self.index}
        self.scaffolds={r['scaffold'] for r in self.index}
        ref=archive('references')
        self.ref=(ref['x'],np.unpackbits(ref['b'],axis=1),ref['h'])
        assert len(self.ref[0])==len(self.index)
        self.continuation=continuation
        self.ext=None
        if continuation:
            from second.engine import State
            self.ext=State(self)

    def cached(self,name,fn):
        if name not in self._resources:
            self._resources[name]=fn()
        return self._resources[name]

    def cat(self,name):
        def obtain():
            from catboost import CatBoostRegressor
            m=CatBoostRegressor()
            m.load_model(str(ART/(name+'.cbm')))
            return m
        return self.cached(name,obtain)

    def nn(self,name,creator):
        def obtain():
            import torch
            m=creator()
            m.load_state_dict(torch.load(ART/(name+'.pt'),map_location='cpu',weights_only=True))
            return m.to(self.device).eval()
        return self.cached(name,obtain)

    def context(self,skip=False):
        def build():
            from tabicl import TabICLRegressor
            from .modern import ICL,ICLHASH
            if sha256(ICL)!=ICLHASH:raise ValueError('Unexpected TabICL checkpoint')
            state=archive('tab3d')
            model=TabICLRegressor(n_estimators=4,batch_size=1,device=self.device,allow_auto_download=False,
                        model_path=str(ICL),use_amp=False,use_fa3=False,n_jobs=4,
                        random_state=SEED,offload_mode='auto')
            model.fit(state['tx'],state['ty'])
            return model,state
        return self.cached('context',build)

    def components(self,x,b,graphs,r,mode):
        import torch
        from .graphs import collate,DMPNN
        if self.ext and mode=='precision':
            enc=self.cached('chemeleon',lambda:DMPNN.foundation().to(self.device).eval())
            with torch.inference_mode():
                h=enc(collate(graphs,self.device)).cpu().numpy()
            return self.ext.evaluate(x,b,h,r)
        from .neural import FrozenReadout,dummy
        keys=self.meta['models'][mode]['weights']
        vals={}
        for kind in ('boost','hybrid','trend'):
            if kind not in keys:continue
            d=x
            if kind=='hybrid':d=np.column_stack((x,b[:,load(ART/'hybrid_bits.json')]))
            if kind=='trend':d=np.column_stack((x,b[:,load(ART/'trend.json')['bits']]))
            preds=[self.cat(f'{kind}_{seed}').predict(d,thread_count=3) for seed in [7,71]]
            vals[kind]=np.mean(preds,0)
            if kind=='trend':vals[kind]+=prior(x)@np.asarray(load(ART/'trend.json')['coef'])
        with torch.inference_mode():
            graph=collate(graphs,self.device)
            dt=torch.as_tensor(x,device=self.device)
            enc=self.cached('chemeleon',lambda:DMPNN.foundation().to(self.device).eval())
            ht=enc(graph)
            h=ht.cpu().numpy()
            if 'frozen' in keys:
                net=[self.nn(f'head_{s}',lambda:FrozenReadout(*dummy())) for s in [19,37,89,173]]
                vals['frozen']=torch.stack([m(dt,ht) for m in net]).mean(0).cpu().numpy()
            for kind in ['direct','residual']:
                if kind not in keys:continue
                from .transfer import Transfer
                vals[kind]=self.nn(kind+'_29',Transfer.empty)(graph,dt).cpu().numpy()
            if 'fusion' in keys:
                from .fusion import Fusion
                v=torch.as_tensor(np.column_stack((x,h,r)),device=self.device)
                vals['fusion']=torch.stack([self.nn(f'fusion_{seed}',Fusion)(v).mean(1)
                                             for seed in [97,347]]).mean(0).cpu().numpy()
        if 'kernel' in keys:
            vals['kernel']=predict_krr(self.cached('kernel',lambda:archive('kernel')),self.ref,x,b,h)
        if 'spatial' in keys:
            state=self.cached('spatial',lambda:archive('spatial'))
            vals['spatial']=predict_krr(state,(self.ref[0],self.ref[1],state['h3']),x,b,r)
        if 'tab3d' in keys:
            model,state=self.context()
            proj=[x[:,state['cols']]]
            for j,view in enumerate([h,r]):
                pc=state[f'pca{j}']
                proj.append(view@pc.T-state[f'mean{j}']@pc.T)
            vals['tab3d']=model.predict(np.column_stack(proj))
        return np.column_stack([vals[k] for k in keys])

    def predict_many(self,smiles,mode='precision'):
        from .graphs import graph
        from threadpoolctl import threadpool_limits
        if mode not in self.meta['models']:raise ValueError('Unknown mode')
        smiles=list(smiles)
        if len(smiles)>48:
            return [v for i in range(0,len(smiles),48) for v in self.predict_many(smiles[i:i+48],mode)]
        result=[None]*len(smiles)
        valid=[]
        for j,s in enumerate(smiles):
            try:
                m,canonical,key,scaffold=parse(s)
                x=descriptors(m)
                if not np.isfinite(x).all():raise ValueError('descriptor_failure')
                g=graph(m)
                geo,ff,seed=None,None,None
                if mode=='precision':
                    from .spatial import geometry
                    try:
                        geo,ff,status,seed=geometry(canonical)
                        if status!=0:raise ValueError('3d_failed')
                    except (ValueError,RuntimeError,OverflowError) as exc:
                        raise ValueError('3d_failed') from exc
                valid.append((j,canonical,key,scaffold,x,bits(m),g,geo,ff,seed))
            except (ValueError,OverflowError) as e:
                msg=str(e)
                result[j]=dict(input=str(s),error=msg,message=ERRORS.get(msg,'输入超出模型支持范围。'))
        if not valid:return result
        with threadpool_limits(limits=5):
            ids,smis,keys,scafs,x,b,gs,xyz,fields,seeds=zip(*valid)
            x,b=np.stack(x),np.stack(b)
            r=None
            if mode=='precision':
                from .spatial import encode,load_model
                r=encode(self.cached('encoder3d',lambda:load_model(self.device)),xyz,self.device)
                if not np.isfinite(r).all():raise RuntimeError('Non-finite 3D embedding')
            values=self.components(x,b,gs,r,mode)
            updated=self.ext if mode=='precision' else None
            bank=updated.index if updated else self.index
            sim=tanimoto(b.astype('f'),(updated.all_bits if updated else self.ref[1]).astype('f'))
            mx=sim.max(axis=1)
            meta=self.meta['models'][mode]
            mean,scale=predict_stack(x,mx,values,meta,self.cat('scale_'+mode))
            half=scale*meta['scale_quantile']['selected']
            if not np.isfinite(mean).all() or not np.isfinite(half).all():
                raise RuntimeError('Non-finite prediction')
        for i,j in enumerate(ids):
            in_fit=keys[i] in (updated.keys if updated else self.seen_keys)
            known=scafs[i] in (updated.scaffolds if updated else self.scaffolds)
            top=np.argsort(-sim[i],kind='stable')[:3]
            molwt=float(x[i,NAMES.index('MolWt')])
            center=float(mean[i])
            lo=float(mean[i]-half[i])
            hi=float(mean[i]+half[i])
            alerts=limitations(x[i],mx[i],in_fit,known,half[i],mode)
            if updated and scale[i]>updated.meta['risk_cut']:
                alerts.append('误差尺度高于开发集第 75 百分位，建议优先实测。')
            if hi>np.log10(1500/molwt):
                alerts.append('区间上界对应极高浓度，勿将其直接用于配液。')
            result[j]=dict(input=str(smiles[j]),canonical=smis[i],mode=mode,device=self.device,
                  logS=center,lower90=lo,upper90=hi,molar_mass=molwt,mol_L=10.**center,
                  mg_L=10.**center*molwt*1000,max_tanimoto=float(mx[i]),in_training=in_fit,
                  known_scaffold=known,scaffold=scafs[i],forcefield=fields[i],conformer_seed=seeds[i],
                  warnings=alerts,components={k:float(v) for k,v in zip(meta['weights'],values[i])},
                  model_version='1.1' if updated else '1.0',
                  neighbors=[dict(smiles=bank[t]['smiles'],logS=float(bank[t]['logS']),
                                  source=bank[t].get('source','AqSolDBc'),
                                  tanimoto=float(sim[i,t]),line=int(bank[t]['lines'].split('|')[0])) for t in top])
        return result

    def predict(self,smiles,mode='precision'):
        return self.predict_many([smiles],mode)[0]
