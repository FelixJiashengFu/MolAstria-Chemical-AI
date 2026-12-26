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

def run():
    model_files=read(BASE/'model-files.json')
    size=check(MODEL,model_files)
    manifest=BASE/'manifest.json'
    if manifest.is_file():
        print('Snapshot files verified:',check(BASE,read(manifest)))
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
    print(f'MolAstria 1.2: {size} model files verified, {len(keys)} unique connectivity keys')

if __name__=='__main__':
    run()
