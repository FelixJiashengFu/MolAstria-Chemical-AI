"""Cross-endpoint kernel over structural channels. No test-set standardization."""
import numpy as np
from rdkit import DataStructs
from .endpoint_nets import TASKS,P_IDX

def graph_scores(h,info):
    # Inputs are standardized CheMeleon coordinates. Scale PCs very mildly.
    return ((h@info['pc'].T)/info['strength']).clip(-9,9).astype('f')
def packed_vectors(packed):
    return [DataStructs.CreateFromBinaryText(row.tobytes()) for row in packed]
def similarity(b,refs):
    # Both compressed sides use the same within-byte order.
    queries=packed_vectors(np.packbits(b,axis=1))
    return np.array([DataStructs.BulkTanimotoSimilarity(fp,refs) for fp in queries],dtype='f')

def cov(cross,pair):
    family=np.array([0,1,1,0,1])
    return (np.eye(5)*(1-pair)+cross+(family[None,:]==family[:,None])*(pair-cross)).astype('f')

def matrix(x,h,sim,rx,rh):
    # All three rational quadratic terms and the Tanimoto term are shared.
    out=.54*sim+.65
    for a,ref,wt,linear in [(x,rx,.45,.12),(h,rh,.63,.12),(x[:,P_IDX],rx[:,P_IDX],.44,.18)]:
        prod=a@ref.T
        dist=(a*a).sum(1)[:,None]+(ref*ref).sum(1)[None,:]-2*prod
        out+=linear*prod/a.shape[1]+wt/(1+.70*np.maximum(0,dist)/a.shape[1])
    return out

def kernel_readout(x,h,sim,prior,state,duals):
    result=[]
    for k in range(0,len(x),128):
        j=slice(k,k+128)
        result.append(matrix(x[j],h[j],sim[j],state['x'],state['h'].astype('f'))@duals)
    return np.vstack(result)+prior
def features_for_trees(x,b,h,selected):
    return np.column_stack([x,h[:,:64],b[:,selected]]).astype('f')
def columns(mat,task):
    return np.column_stack([mat,np.eye(len(TASKS),dtype='f')[task]])
def boosted(model,mat,prior,ntree_end=0):
    return np.column_stack([model.predict(columns(mat,np.full(len(mat),j)),ntree_end=int(ntree_end),thread_count=3)
                            for j in range(len(TASKS))])+prior
