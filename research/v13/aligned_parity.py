"""Model equivalence test: run the exported arrays with the exact same frozen feature matrices."""
from pathlib import Path
import numpy as np,csv,json,time,sys
from molsol.common import load,MODEL_DIR
from molsol.adaptive import paired_transfer
from molsol.endpoints import Ensemble
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'MolAstria-1.2'
C=BASE/'cache'
OUT=BASE/'results'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    roots={'aq':OLD/'raw/v10','epa':OLD/'raw/v11','chem':OLD/'cache/new'}
    mat={k:tuple(np.load(p/(name+'.npy'),mmap_mode='r') for name in ('desc','bits','graph')) for k,p in roots.items()}
    with np.load(C/'extra2d.npz') as z:
        mat['extra']=(z['x'],np.unpackbits(z['b'],axis=1),np.load(C/'extra_graph.npy',mmap_mode='r'))
    data=read(OUT/'final-paired.csv')
    path=MODEL_DIR/'v13'
    m=Ensemble(path,load(path/'model.json'),'cpu')
    guard=load(path/'support.json')
    delta=[]
    t=time.time()
    for i in range(0,len(data),128):
        rows=data[i:i+128]
        ids=[r['feature'].split(':') for r in rows]
        args=[np.stack([mat[k][j][int(ix)] for k,ix in ids]) for j in range(3)]
        parts=m.components(*args)
        z={end:m.readout(parts,[r['scaffold'] for r in rows],end) for end in ['auto','water','intrinsic','kinetic','buffer']}
        s=z['intrinsic']
        mu,ss,*_=paired_transfer(args[0],z['auto']['pred'],s['pred'],s['scale'],guard)
        for j,r in enumerate(rows):
            for end,obj in z.items():
                delta.append((abs(obj['pred'][j]-float(r[end])),abs(obj['half'][j]-float(r[end+'_half']))))
            if r['endpoint']=='intrinsic':
                delta.append((abs(mu[j]-float(r['v13'])),abs(ss[j]*guard['calibration']['selected']-float(r['half13']))))
        if i%2048==0:print('aligned',i+len(rows),round(time.time()-t,2),np.max(delta,axis=0),flush=True)
    peak=np.max(delta,axis=0)
    rec=dict(n=len(data),checks=len(delta),max_logS=peak[0],max_radius=peak[1],seconds=time.time()-t)
    (OUT/'aligned.json').write_text(json.dumps(rec,indent=2))
    print(rec)
    if np.max(peak)>=.001:raise ValueError('Independent implementation mismatch.')
if __name__=='__main__':main()
