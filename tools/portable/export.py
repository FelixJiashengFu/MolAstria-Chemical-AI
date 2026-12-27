"""Convert a trusted 1.3 checkpoint into safe tensor arrays for CPU-only deployment."""
from pathlib import Path
import os,json,sys,hashlib,gc,tempfile,shutil,subprocess
ROOT=Path(__file__).resolve().parents[2]
MODELS=ROOT/'.models'
V=MODELS/'v13'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def save(p,info):p.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tensors(out):
    import torch,numpy as np
    torch.set_num_threads(2)
    state=torch.load(MODELS/'pretrained/chemeleon_mp.pt',map_location='cpu',weights_only=True)
    assert state['hyper_parameters']['depth']==6
    w={k:v.numpy() for k,v in state['state_dict'].items()}
    assert set(w)=={'W_i.weight','W_h.weight','W_o.weight','W_o.bias'}
    np.savez(out/'pretrained/chemeleon_mp.npz',**w)
    del state,w
    for p in sorted(V.glob('*.pt')):
        weights=torch.load(p,map_location='cpu',weights_only=True)
        np.savez(out/'v13'/(p.stem+'.npz'),**{k:v.numpy() for k,v in weights.items()})
    print('Exported graph encoder and 15 readouts',flush=True)
def trees(out,name):
    import numpy as np
    from catboost import CatBoostRegressor
    model=CatBoostRegressor().load_model(str(V/(name+'.cbm')))
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'view.json'
        model.save_model(str(path),format='json')
        params=read(path)
    feature_map={z['feature_index']:z['flat_feature_index'] for z in params['features_info']['float_features']}
    layers=params['oblivious_trees']
    assert len(layers)==model.tree_count_
    n=max(len(t['splits'] or []) for t in layers)
    index=np.zeros((len(layers),n),dtype=np.int32)
    borders=np.full_like(index,np.inf,dtype=np.float32)
    counts=model.get_tree_leaf_counts()
    starts=(np.cumsum(counts)-counts).astype(np.int32)
    leaves=model.get_leaf_values()
    assert len(leaves)==sum(map(int,counts))
    for i,t in enumerate(layers):
        tests=t['splits'] or []
        assert (1<<len(tests))==counts[i]
        for j,r in enumerate(tests):
            if r['split_type']!='FloatFeature':raise ValueError('Only numeric symmetric splits are supported')
            index[i,j]=feature_map[r['float_feature_index']]
            borders[i,j]=r['border']
    scale,bias=model.get_scale_and_bias()
    dest=out/'v13'/(name+'.npz')
    np.savez_compressed(dest,starts=starts,features=index,borders=borders,leaves=leaves,scale=scale,bias=bias)
    runtime=load_arrays().SymmetricTrees().load_model(dest)
    random=np.random.default_rng(7019)
    x=random.standard_normal((120,len(model.feature_names_))).astype('f')
    for i in range(0,120,2):x[i,::2]=0
    a=model.predict(x,thread_count=3)
    b=runtime.predict(x)
    err=float(np.max(np.abs(a-b)))
    print(name,len(layers),'trees. Absolute array error',err,flush=True)
    assert err<1.e-8

def load_arrays():
    import importlib.util
    sys.path.insert(0,str(ROOT))
    spec=importlib.util.spec_from_file_location('molsol.arrays',Path(__file__).with_name('arrays.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def prepare(out):
    source=read(ROOT/'model-files.json')
    for name,r in source.items():
        if name.startswith('v13/') or name=='pretrained/chemeleon_mp.pt':
            if sha(MODELS/name)!=r['sha256']:raise ValueError('Invalid source file '+name)
    (out/'v13').mkdir(exist_ok=True,parents=True)
    (out/'pretrained').mkdir(exist_ok=True,parents=True)
    for x in V.iterdir():
        if x.suffix not in ('.pt','.cbm','.json'):shutil.copyfile(x,out/'v13'/x.name)
    if not (out/'pretrained/chemeleon_mp.npz').exists() or len(list((out/'v13').glob('*-*.npz')))!=15:
        subprocess.run([sys.executable,'-B',__file__,str(out),'encoder'],check=True)
    for name in ['assisted','tree6x','tree7x']:
        subprocess.run([sys.executable,'-B',__file__,str(out),name],check=True)
    v=out/'v13'
    p=read(V/'model.json')
    p['encoder']=sha(out/'pretrained/chemeleon_mp.npz')
    p['format']='portable-numpy-1'
    p['sha256']={Path(k).stem+'.npz' if k.endswith(('.pt','.cbm')) else k:
            sha(v/(Path(k).stem+'.npz' if k.endswith(('.pt','.cbm')) else k)) for k in p['sha256']}
    save(v/'model.json',p)
    save(v/'support.json',dict(read(V/'support.json'),parent=sha(v/'model.json')))
    save(v/'assisted.json',dict(read(V/'assisted.json'),parent=sha(v/'support.json'),tree=sha(v/'assisted.npz')))
    model_files={f.relative_to(out).as_posix():dict(size=f.stat().st_size,sha256=sha(f))
                 for f in sorted(out.rglob('*')) if f.is_file() and f.parent in (v,out/'pretrained')}
    assert len(model_files)==30,len(model_files)
    save(out.parent/'model-files.json',model_files)
    added=read(ROOT/'model-files-1.4.json')
    (out/'v14').mkdir(exist_ok=True)
    for k,entry in added.items():
        if not k.startswith('v14/') or not (MODELS/k).resolve().is_relative_to((MODELS/'v14').resolve()):
            raise ValueError('Invalid revision file '+k)
        if sha(MODELS/k)!=entry['sha256']:raise ValueError('Invalid 1.4 weights '+k)
        shutil.copyfile(MODELS/k,out/k)
    shutil.copyfile(ROOT/'model-files-1.4.json',out.parent/'model-files-1.4.json')
    print('Portable models',len(model_files)+len(added),'bytes',sum(r['size'] for r in {**model_files,**added}.values()))
if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve()
    if dest==MODELS.resolve():raise ValueError('Export must not modify the training snapshot')
    if len(sys.argv)==2:prepare(dest)
    elif sys.argv[2]=='encoder':tensors(dest)
    else:trees(dest,sys.argv[2])
