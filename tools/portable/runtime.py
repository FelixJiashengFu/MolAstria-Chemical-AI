"""Prepare a relocatable Windows x64 runtime from the verified Python archive and installed wheels."""
from pathlib import Path
from importlib.metadata import distribution
import sys,zipfile,hashlib,shutil,base64,json
PINNED={'numpy':'2.5.4','pillow':'13.0.0','rdkit':'2026.9.1','threadpoolctl':'3.8.0',
        'PySide6-Essentials':'6.12.1','shiboken6':'6.12.1'}
RUNTIME_SHA='4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
def include(rel):
    parts=rel.parts
    if not parts or rel.is_absolute() or '..' in parts or '__pycache__' in parts or rel.suffix in ('.pyc','.pyo','.pth'):return False
    if parts[0].endswith('.dist-info'):
        return rel.name in ('METADATA','WHEEL') or any('license' in x.lower() or 'copying' in x.lower() or 'notice' in x.lower() for x in parts)
    if parts[0]=='PySide6':
        if len(parts)==2:
            if rel.suffix=='.dll':
                if rel.name.startswith('Qt6'):return rel.stem in ('Qt6Core','Qt6Gui','Qt6Widgets','Qt6Test','Qt6Network','Qt6Svg')
                return rel.stem not in ('opengl32sw','pyside6qml.abi3')
            if rel.suffix=='.pyd':return rel.stem in ('QtCore','QtGui','QtWidgets','QtTest','QtNetwork','QtSvg')
            return rel.suffix=='.py'
        if parts[1] in ('support','scripts') and rel.suffix=='.py':return True
        if parts[1]=='plugins':
            return rel.name in ('qwindows.dll','qminimal.dll','qoffscreen.dll','qwindowsvistastyle.dll','qmodernwindowsstyle.dll',
                                'qico.dll','qjpeg.dll','qsvg.dll')
        return False
    if parts[0]=='rdkit-stubs' or 'tests' in parts or rel.suffix in ('.h','.hpp','.pyi','.lib','.cpp','.exp','.pdb'):return False
    if parts[0]=='rdkit' and len(parts)>1 and parts[1]=='Contrib':return False
    return True
def install(root,cache):
    if sys.version_info[:2]!=(3,12) or sys.platform!='win32':raise RuntimeError('Requires matching 3.12 Windows wheels')
    rt=root/'runtime'
    embed=cache/'python-3.12.10-embed-amd64.zip'
    if hashlib.sha256(embed.read_bytes()).hexdigest()!=RUNTIME_SHA:raise ValueError('Incorrect CPython runtime')
    if rt.exists():raise FileExistsError(rt)
    rt.mkdir(parents=True)
    with zipfile.ZipFile(embed) as z:
        for f in z.infolist():
            if not (rt/f.filename).resolve().is_relative_to(rt.resolve()):raise ValueError(f.filename)
        z.extractall(rt)
    # Embedded Python uses only the explicitly enumerated local paths.
    (rt/'python312._pth').write_text('python312.zip\n.\npackages\n..\n',encoding='ascii')
    (rt/'qt.conf').write_text('[Paths]\nPrefix = packages/PySide6\nPlugins = plugins\n',encoding='ascii')
    manifest={}
    for name,version in PINNED.items():
        dist=distribution(name)
        if dist.version!=version:raise ValueError(f'Unexpected wheel {name} {dist.version}')
        n=0
        for file in dist.files:
            rel=Path(str(file))
            if not include(rel):continue
            source=file.locate()
            if not source.resolve().is_relative_to(Path(dist.locate_file('')).resolve()):raise RuntimeError(str(rel))
            if not source.is_file():raise ValueError('Missing '+str(rel))
            content=source.read_bytes()
            if file.hash is None or file.hash.mode!='sha256':raise ValueError('Missing digest '+str(rel))
            real=base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b'=').decode('ascii')
            if file.hash.value!=real:raise ValueError('Invalid wheel file '+str(rel))
            target=rt/'packages'/rel
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open('xb') as fp:fp.write(content)
            n+=1
        print('Verified',name,version,n,'components',flush=True)
        manifest[name]=dict(version=version,count=n)
    for name in ['LGPL-3.0.txt','GPL-3.0.txt']:
        shutil.copyfile(cache/name,rt/name)
    (rt/'versions.json').write_text(json.dumps(dict(python='3.12.10',archive=RUNTIME_SHA,wheels=manifest),indent=2),encoding='utf8')
    (rt/'NOTICE.txt').write_text(
        'MolAstria 1.4.0 Windows x64 runtime. This build is unsigned.\n'
        'CPython 3.12.10, https://www.python.org/downloads/release/python-31210/ . See LICENSE.txt.\n'
        'The runtime contains a subset of the installed NumPy, RDKit, Pillow, PySide6 Essentials, Shiboken6 and threadpoolctl wheels.\n'
        'Version information is in versions.json and included license notices are in packages/*.dist-info.\n'
        'Qt, PySide6 and Shiboken6 are separate dynamically loaded libraries, available under LGPL v3.\n'
        'Library files are unmodified and replaceable. See LGPL-3.0.txt and GPL-3.0.txt.\n'
        'Corresponding upstream source: https://code.qt.io/cgit/qt/qtbase.git/ and https://code.qt.io/cgit/pyside/pyside-setup.git/ .\n'
        'Corresponding sources and licenses: https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Library-Sources.zip\n',encoding='utf8')
if __name__=='__main__':install(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
