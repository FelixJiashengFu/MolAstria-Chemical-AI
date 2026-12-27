"""Verify a GitHub checkout, full release archive or flat Hub snapshot without a network connection."""
import csv
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT = BASE if (BASE/'artifacts/model.json').is_file() else BASE/'.models'
MODEL = Path(os.environ.get('MOLASTRIA_MODEL_DIR') or DEFAULT).expanduser().resolve()

def read(file):
    return json.loads(file.read_text(encoding='utf-8'))

def check(root, files):
    for name, expected in files.items():
        path=root/name
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f'Invalid path {name}')
        if not path.is_file() or path.stat().st_size!=expected['size']:
            raise ValueError(f'Missing file or wrong size: {name}')
        with path.open('rb') as f:
            actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected['sha256']:
            raise ValueError(f'Checksum mismatch: {name}')
    return len(files)

def graph(model_files):
    config=read(MODEL/'v13/model.json')
    if config['version']!='1.3' or config['target_coverage']!=.9:
        raise ValueError('Incorrect 1.3 model or coverage')
    for name,h in config['sha256'].items():
        if model_files['v13/'+name]['sha256']!=h:raise ValueError('Unexpected graph model file '+name)
    if config['encoder']!=model_files['pretrained/chemeleon_mp.pt']['sha256']:
        raise ValueError('Unexpected graph encoder')
    if read(MODEL/'v13/support.json')['parent']!=model_files['v13/model.json']['sha256']:
        raise ValueError('Incorrect S0 transfer model')
    assisted=read(MODEL/'v13/assisted.json')
    if assisted['parent']!=model_files['v13/support.json']['sha256'] or assisted['tree']!=model_files['v13/assisted.cbm']['sha256']:
        raise ValueError('Invalid lab-assisted model')
    if set(config['quantiles'])!={'auto','water','buffer','intrinsic','kinetic'}:
        raise ValueError('Endpoint calibration missing')
    keys=set()
    pairs=set()
    for name,n in [('references.csv','n_exact'),('limit-keys.csv','n_limits')]:
        with (MODEL/'v13'/name).open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=config[n]:raise ValueError('1.3 reference count error')
        for r in rows:
            pair=(r['key'],r['task'])
            if len(r['key'])!=14 or pair in pairs or r['task'] not in config['heads']:
                raise ValueError('Invalid key or endpoint pair')
            keys.add(r['key']);pairs.add(pair)
    if len(keys)!=config['n_structures'] or len(pairs)!=config['n_samples']:
        raise ValueError('Incorrect training identities')
    print(f'MolAstria 1.3 verified: {len(keys)} structures, {len(pairs)} training rows')

def revision(parent_files):
    added=read(BASE/'model-files-1.4.json')
    if not all(k.startswith('v14/') for k in added):
        raise ValueError('Invalid 1.4 manifest')
    count=check(MODEL,added)
    meta=read(MODEL/'v14/model.json')
    if meta['version']!='1.4' or meta['target_coverage']!=.90:
        raise ValueError('Wrong revision or interval target')
    if meta['parent_norm']!=parent_files['v13/norm.npz']['sha256'] or meta['parent_bank']!=parent_files['v13/bank.npz']['sha256']:
        raise ValueError('1.4 requires the matching 1.3 reference bank and normalization')
    if set(added)!={'v14/model.json'}|{'v14/'+k for k in meta['sha256']}:
        raise ValueError('Unexpected 1.4 asset list')
    if any(added['v14/'+k]['sha256']!=v for k,v in meta['sha256'].items()):
        raise ValueError('Unexpected 1.4 state')
    if set(meta['quantiles'])!={'auto','buffer','kinetic','literature'}:
        raise ValueError('Missing 1.4 endpoint calibration')
    settings=meta['calibration']
    if (settings['probability']['n'],settings['interval']['n'])!=(2900,2594) or meta['thermal']['calibration']['n']!=14:
        raise ValueError('Calibration record mismatch')
    if len(set(meta['assay_only']+meta['continued']))!=12 or meta['n_structures']!=55368:
        raise ValueError('Incorrect graph heads or training set size')
    print('MolAstria 1.4 verified. 55,368 training identities and 12 screen readouts.')
    return count

def run():
    model_files=read(BASE/'model-files.json')
    size=check(MODEL,model_files)
    manifest=BASE/'manifest.json'
    if manifest.is_file():
        print('Snapshot files verified:',check(BASE,read(manifest)))
    graph(model_files)
    size+=revision(model_files)
    if 'v12/model.json' not in model_files:
        print(f'Graph package: {size} model files verified')
        return
    meta=read(MODEL/'v12/model.json')
    if meta['parent']!=model_files['tuned/delta.json']['sha256'] or meta['version']!='1.2':
        raise ValueError('Unexpected continuation parent or version')
    for name,value in meta['sha256'].items():
        if model_files['v12/'+name]['sha256']!=value:
            raise ValueError(f'Inconsistent continuation: {name}')
    keys=set()
    for file in ('artifacts/training_index.csv','tuned/additions.csv','v12/records.csv'):
        with (MODEL/file).open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                key=row['key']
                if len(key)!=14 or key in keys:
                    raise ValueError(f'Unexpected connectivity key: {key}')
                keys.add(key)
    if len(keys)!=meta['n_train'] or abs(sum(meta['weights'].values())-1)>1.e-9:
        raise ValueError('Inconsistent training index or mixture coefficients')
    print(f'Full package: {size} model files verified. Legacy 1.2: {len(keys)} unique connectivity keys')

if __name__=='__main__':
    run()
