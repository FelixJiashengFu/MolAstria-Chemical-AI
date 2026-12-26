"""Create an independent 3D baseline for each additional evaluation structure."""
from scan import BASE,APP,read
from molsol.common import sha256,dump,load
from molsol.spatial import geometry,FIELDS
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time,numpy as np
OUT=BASE/'cache/controls'
def make(r):
    i,s=r
    try:
        geo,ff,status,seed=geometry(s)
        if status!=0:raise ValueError('3d_failed')
        return i,geo,''
    except (ValueError,OverflowError,RuntimeError) as e:return i,None,str(e)
def main():
    table=BASE/'results/partitions.csv'
    digest=sha256(table)
    valid=[(int(r['idx']),r['smiles']) for r in read(table) if r['panel'] in ('biogen','chembl_s0','kin_recent','bound_recent')]
    print('Control structures',len(valid))
    OUT.mkdir(exist_ok=True)
    start=time.time()
    with ProcessPoolExecutor(4) as pool:
        for k in range(0,len(valid),144):
            f=OUT/f'{k:05d}.npz'
            j=f.with_suffix('.json')
            if f.exists() and j.exists() and load(j)['index']==digest and load(j)['sha']==sha256(f): continue
            batch=list(pool.map(make,valid[k:k+144],chunksize=2))
            arr=[(i,v) for i,v,e in batch if v is not None]
            arrays={name:np.concatenate([g[name] for _,g in arr],axis=1 if name=='edge_index' else 0) for name in FIELDS}
            arrays['sizes']=np.array([[i,len(g['node_float']),len(g['edge_codes'])] for i,g in arr])
            arrays['desc']=np.zeros((len(arr),1),'f')
            arrays['bits']=np.zeros((len(arr),1),'uint8')
            np.savez(f,**arrays)
            dump(j,dict(sha=sha256(f),index=digest,errors={str(i):e for i,v,e in batch if e}))
            print('Control conformers',k+len(batch),len(valid),'unavailable',len(batch)-len(arr),'seconds',round(time.time()-start,1))
if __name__=='__main__':main()
