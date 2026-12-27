"""Lightweight graph cache for the trainable local message network, no holdout labels."""
from base14 import *
from molsol.graphs import graph
from rdkit import Chem,rdBase
from encode import lower_priority
import time
G=C/'atom'
BLOCK=512
def collect(rows):
    atom=[];bond=[];edges=[];counts=[];nedge=[]
    for r in rows:
        m=Chem.MolFromSmiles(r['smiles'])
        if m is None:raise ValueError(r['idx'])
        v,e,src=graph(m)
        atom.append(v);bond.append(e);edges.append(src.astype('uint8'))
        counts.append(len(v));nedge.append(len(src))
    return dict(atom=np.vstack(atom),bond=np.vstack(bond).astype('uint8'),src=np.concatenate(edges),
                counts=np.array(counts,np.int32),nedge=np.array(nedge,np.int32))
def build(mode):
    st=time.time()
    guard()
    G.mkdir(exist_ok=True)
    rows=assay_rows(mode)+history(mode)
    print('Graphs',mode,len(rows),flush=True)
    files=[]
    for i in range(0,len(rows),BLOCK):
        path=G/(mode+'-'+str(i)+'.npz')
        chunk=rows[i:i+BLOCK]
        if not path.exists():
            z=collect(chunk)
            np.savez_compressed(path,**z,keys=np.array([r['key'] for r in chunk]))
        with np.load(path) as z:assert z['keys'].tolist()==[r['key'] for r in chunk]
        files.append(dict(path=path.name,sha=sha(path)))
        if i%8192==0:print('Graphs',mode,i,round(time.time()-st,1),flush=True)
    save(G/(mode+'.json'),dict(n=len(rows),files=files,source=sha(APP/'molsol/graphs.py')))
    print(mode,'seconds',time.time()-st)
if __name__=='__main__':
    lower_priority()
    for part in ('fit','dev'):build(part)
