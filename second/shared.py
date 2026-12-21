import os, csv, time, hashlib
import numpy as np
from molsol.common import *
from molsol.fusion import Fusion
from molsol.kernel import tanimoto, predict_krr
from molsol.predict import Predictor, archive
import torch
TUNED=MODEL_DIR/'tuned'
W=load(ART/'model.json')['models']['precision']['weights']
assert list(W)==['hybrid','spatial','fusion','tab3d']
def load_branch(seed,device='cpu',tuned=False):
    model=Fusion()
    state=torch.load((TUNED if tuned else ART)/f'fusion_{seed}.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()
def branch_predict(models,data,device):
    with torch.inference_mode():
        return np.concatenate([torch.stack([m(a).mean(1) for m in models]).mean(0).cpu().numpy()
            for a in torch.as_tensor(data,dtype=torch.float32,device=device).split(192)])
def context_features(d,h,r,s):
    return np.column_stack([d[:,s['cols']]]+[v@s[f'pca{j}'].T-s[f'mean{j}']@s[f'pca{j}'].T for j,v in enumerate([h,r])])
