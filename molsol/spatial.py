from pathlib import Path
import sys, os, time, csv
import numpy as np
from .common import MODEL_DIR,CACHE,ROOT,RESULTS,ART,VENDOR,sha256,load,dump
from rdkit import Chem,rdBase
from rdkit.Chem import rdDistGeom,rdForceFieldHelpers as FF
sys.path.insert(0,str(VENDOR/'encoder'))
from monroe.model.featurizer import build_from_mol_and_coords
SRC=MODEL_DIR/'vendor/monroe_src/checkpoints/default'
WEIGHT_HASH='df996e8e98b12a3cda5fe5acbef3e1e9a4ea31946d3736461cd07e53a5bf205a'
SEED3D=2026
FIELDS=['node_float','node_codes','edge_index','edge_codes','pos_rdkit']
def geometry(smi):
    with rdBase.BlockLogs():
        m=Chem.AddHs(Chem.MolFromSmiles(smi),addCoords=False)
        Chem.AssignStereochemistry(m,cleanIt=True,force=True)
        for seed in range(SEED3D,SEED3D+4):
            p=rdDistGeom.ETKDGv3()
            if seed>=SEED3D+2:
                # Plain distance geometry can find strained bridged-ring conformers
                # when the experimental torsion preferences are incompatible.
                p=rdDistGeom.EmbedParameters()
                p.ignoreSmoothingFailures=True
                p.useExpTorsionAnglePrefs=False
                p.useBasicKnowledge=False
            p.randomSeed=seed
            p.enforceChirality=True
            p.useRandomCoords=True
            p.maxIterations=160
            p.numThreads=1
            if rdDistGeom.EmbedMolecule(m,p)>=0:break
        else:raise ValueError('etkdg_failed')
        props=FF.MMFFGetMoleculeProperties(m,mmffVariant='MMFF94s')
        if props is not None:
            field=FF.MMFFGetMoleculeForceField(m,props)
            name='MMFF94s'
        elif FF.UFFHasAllMoleculeParams(m):
            field=FF.UFFGetMoleculeForceField(m)
            name='UFF'
        else:raise ValueError('missing_forcefield')
        stat=field.Minimize(maxIts=500)
        if stat!=0:stat=field.Minimize(maxIts=500)
        if stat!=0:stat=field.Minimize(maxIts=4000)
        pos=m.GetConformer().GetPositions().astype('f')
        if not np.isfinite(pos).all():raise ValueError('invalid_geometry')
        return build_from_mol_and_coords(m,pos,stereo_augmentation=True,symmetrize=True),name,int(stat),seed
def load_model(device):
    import torch
    from monroe.model.grit import GritTransformer
    from monroe.model.constants import NODE_FEAT_LIST_ONE_HOT,EDGE_FEAT_LIST_ONE_HOT,NODE_FEAT_LIST_FLOAT
    if sha256(SRC/'weights.pt')!=WEIGHT_HASH:raise ValueError('Unexpected Monroe weights')
    weights=torch.load(SRC/'weights.pt',weights_only=True,map_location='cpu',mmap=True)
    model=GritTransformer(node_feature_vocab=NODE_FEAT_LIST_ONE_HOT,edge_feature_vocab=EDGE_FEAT_LIST_ONE_HOT,
                          node_float_dim=len(NODE_FEAT_LIST_FLOAT),**load(SRC/'config.json')['encoder'])
    state={k.replace('._orig_mod.','.').removeprefix('encoder.'):v for k,v in weights.items() if k.startswith('encoder.')}
    model.load_state_dict(state,strict=True)
    return model.eval().to(device)
def pyg(g):
    import torch
    from torch_geometric.data import Data
    return Data(x=torch.as_tensor(g['node_float'],dtype=torch.float32),
                node_codes=torch.as_tensor(g['node_codes'],dtype=torch.long),
                edge_index=torch.as_tensor(g['edge_index'],dtype=torch.long),
                edge_codes=torch.as_tensor(g['edge_codes'],dtype=torch.long),
                pos_in=torch.as_tensor(g['pos_rdkit'],dtype=torch.float32))
def encode(model,items,device='cpu'):
    import torch
    from torch_geometric.data import Batch
    y=np.full((len(items),720),np.nan,dtype=np.float32)
    indices=[i for i,g in enumerate(items) if g is not None]
    indices.sort(key=lambda i:len(items[i]['node_float']))
    with torch.inference_mode():
        for start in range(0,len(indices),24):
            ii=indices[start:start+24]
            batch=Batch.from_data_list([pyg(items[i]) for i in ii]).to(device)
            emb,_=model(batch)
            y[ii]=emb.cpu().numpy()
            if start%960==0 and len(items)>100:print('encoded',start,len(items),flush=True)
    return y
