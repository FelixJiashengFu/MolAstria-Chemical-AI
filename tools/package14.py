"""Build a local, offline 1.4 archive from the Git index or a prepared Windows directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

APP = Path(__file__).resolve().parents[1]
OMIT = {'.git', '.venv', '.cache', '__pycache__', 'cache', 'raw', 'logs', '.env'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode('utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_path(base, name):
    path = base/name
    rel = PurePosixPath(name)
    if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base.resolve()) or
            rel.is_absolute() or '..' in rel.parts or any(c in name for c in ('\\', ':', '\0')) or
            set(rel.parts) & OMIT or path.suffix in ('.pyc', '.pyo')):
        raise ValueError(f'Unexpected path {name}')
    return path


def listed_files(base, graph=False):
    if base == APP:
        names = subprocess.check_output(['git', '-C', str(APP), 'ls-files', '-z']).decode('utf-8').strip('\0').split('\0')
        if graph:
            keep = {'README.md','README.zh-CN.md','README-1.3.md','README-1.3.zh-CN.md',
                    'README-1.2.md','README-1.2.zh-CN.md','verify.py','smoke_test.py',
                    'download_model.py','start_desktop.py','model-files-1.4.json','ATTRIBUTION.md',
                    'Open MolAstria 1.4.cmd','Predict.cmd','examples.csv','requirements-graph.txt',
                    'vendor/encoder/LICENSE','tests/test_revision14.py','tests/test_endpoints.py','tools/check_desktop14.py',
                    'tools/portable/README.md','results/example-1.3.json','results/example-1.4.json',
                    'results/report-1.3.html','results/report-1.4.html','research/v13/README.md',
                    'research/v13/protocol.md','research/v13/support.md','research/v13/physical.md'}
            prefixes = ('licenses/','molsol/','examples/','docs/','results/v14/','results/v13/','research/v14/')
            names = [n for n in names if n in keep or n.startswith(prefixes)]
    else:
        names = [p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file() and
                 not (set(p.relative_to(base).parts) & OMIT) and
                 not p.is_relative_to(base/'.models') and p != base/'manifest.json']
    files = {}
    for name in names:
        if name == 'model-files.json':
            continue
        f = checked_path(base,name)
        if name.startswith('.models/') or name.startswith(('.env', '.git/')):
            raise ValueError('Model files must be enumerated in their own manifests')
        if base == APP and f.stat().st_size > 20_000_000:
            raise ValueError('Unexpected large source file '+name)
        if not name.startswith('runtime/') and f.suffix in ('.txt','.py','.md','.json','.html','.cmd','.csv','.sh'):
            body = f.read_text(encoding='utf8')
            if any(s in body for s in ('C:\\'+'Users\\', 'C:/'+'Users/', 'codex-remote-'+'attachments')):
                raise ValueError('Machine-specific path in '+name)
        files[name] = f
    for item in ['molsol/revision.py','molsol/experiment_dialog.py','results/report-1.4.html',
                 'results/example-1.4.json','tests/test_revision14.py','model-files-1.4.json','verify.py']:
        if item not in files:
            raise ValueError('Missing required source '+item)
    return files


def collect(kind, portable):
    base = portable if kind=='Windows-x64' else APP
    if base is None or not base.is_dir():
        raise ValueError('Supply a built Windows client using --portable')
    files = listed_files(base,kind=='Graph')
    parent = read(base/'model-files.json')
    if kind=='Graph':
        parent = {k:v for k,v in parent.items() if k.startswith('v13/') or k=='pretrained/chemeleon_mp.pt'}
    revision = read(base/'model-files-1.4.json')
    if len(parent)!=(72 if kind=='Full' else 30) or len(revision)!=19:
        raise ValueError('Unexpected model inventory')
    if kind=='Windows-x64':
        if not {'runtime/python.exe','runtime/pythonw.exe','Open MolAstria.cmd','Predict.cmd','Check.cmd'} <= files.keys():
            raise ValueError('Incomplete Windows client')
        if any(k.startswith('runtime/packages/torch') for k in files):
            raise ValueError('Portable archives should use the independent CPU runtime')
    for name,entry in {**parent,**revision}.items():
        path = checked_path(base/'.models',name)
        if path.stat().st_size!=entry['size'] or digest(path)!=entry['sha256']:
            raise ValueError('Corrupt weight '+name)
        files['.models/'+name]=path
    files['model-files.json'] = encode(parent) if kind=='Graph' else base/'model-files.json'
    if len(files)!=len({k.casefold() for k in files}):
        raise ValueError('Colliding file names')
    return files


def package(kind, output, portable):
    files=collect(kind,portable)
    package_name = f'MolAstria-1.4-{kind}'
    output.mkdir(parents=True,exist_ok=True)
    archive = output/(package_name+'.zip')
    entries = {}
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name,src in sorted(files.items()):
            internal=package_name+'/'+name
            if isinstance(src,bytes):
                z.writestr(internal,src)
                entries[name]=dict(sha256=hashlib.sha256(src).hexdigest(),size=len(src))
            else:
                stored=src.suffix.lower() in ('.npz','.pt','.zip','.png','.ckpt')
                z.write(src,internal,compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
                entries[name]=dict(sha256=digest(src),size=src.stat().st_size)
        z.writestr(package_name+'/manifest.json',encode(entries))
    with zipfile.ZipFile(archive) as z:
        root=package_name+'/'
        if len(z.namelist())!=len(entries)+1 or json.loads(z.read(root+'manifest.json'))!=entries:
            raise ValueError('Archive manifest mismatch')
        for name,entry in entries.items():
            with z.open(root+name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=entry['sha256']:
                    raise ValueError('Archive content mismatch in '+name)
    print(archive.name,archive.stat().st_size,len(entries),digest(archive),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['Windows-x64','Graph','Full'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--portable',type=Path)
    args=parser.parse_args()
    package(args.kind,args.out,args.portable)
