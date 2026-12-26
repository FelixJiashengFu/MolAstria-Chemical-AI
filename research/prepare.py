"""Set up the continuation recipe in a new folder. No raw measurements are downloaded."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]

def prepare(dst):
    dst=dst.expanduser().resolve()
    if dst.exists() or dst.is_relative_to(REPO):
        raise ValueError('Choose a new directory outside the checkout.')
    model_dir=Path(os.environ.get('MOLASTRIA_MODEL_DIR') or REPO/'.models').expanduser().resolve()
    parent=json.loads((REPO/'research/parent-files.json').read_text('utf8'))
    if len(parent)!=34:raise ValueError('Unexpected parent manifest')
    for name,meta in parent.items():
        with (model_dir/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
                raise ValueError('Invalid 1.1 parent asset '+name)
    dst.mkdir(parents=True)
    for sub in ('cache','raw','results','logs'):(dst/sub).mkdir()
    for folder in ('molsol','second','enhanced','vendor/encoder','research/training'):
        target=dst/('training' if folder=='research/training' else folder)
        shutil.copytree(REPO/folder,target,ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
    for name in ('bounded.py','PROTOCOL.md','COMPACT.md','INTERVALS.md','requirements.txt'):
        shutil.copyfile(REPO/name,dst/name)
    shutil.copyfile(REPO/'research/parent-files.json',dst/'model-files.json')
    for name in parent:
        output=dst/'.models'/name
        output.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(model_dir/name,output)
    print('Created',dst,'with 34 verified 1.1 files. See research/README.md for required data.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory',type=Path)
    prepare(parser.parse_args().new_directory)
