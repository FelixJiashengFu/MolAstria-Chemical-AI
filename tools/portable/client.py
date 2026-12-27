"""Build the NumPy-only client from the locked application sources. No source edits in-place."""
from pathlib import Path
import ast,shutil,sys,json,textwrap,hashlib
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'molsol'
def read(name):return (SOURCE/(name+'.py')).read_text(encoding='utf-8')
def exact(src,prior,new):
    if src.count(prior)!=1:raise ValueError('Unexpected upstream layout for '+prior)
    return src.replace(prior,new)
def save(p,body):
    if p.suffix=='.py':ast.parse(body)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(body,encoding='utf8',newline='\r\n' if p.suffix=='.cmd' else '\n')
def build(dest):
    if dest==ROOT:raise ValueError('Do not replace the source tree')
    target=dest/'molsol'
    target.mkdir(exist_ok=True,parents=True)
    def write(name,s):save(target/(name+'.py'),s)
    for name in ['__init__','common','chemistry','endpoint_catalog','endpoint_math','endpoint_kernel',
                 'adaptive','scenario','ph_dialog','local_calibration','lab_dialog',
                 'screen_math','temperature','transfer14','readouts14','revision','experiment_dialog']:
        write(name,read(name))
    shutil.copyfile(Path(__file__).with_name('arrays.py'),target/'arrays.py')
    z=read('graphs')
    write('graphs','import numpy as np\nfrom rdkit import Chem\n'+z[z.index('HYB='):z.index('class Batch')])
    z=read('endpoint_nets')
    write('endpoint_nets','import numpy as np\nfrom .arrays import readout as forward,restore\n'+
        z[z.index('from .chemistry'):z.index('class Head')]+z[z.index('def transform'):z.index('@torch.inference_mode()')])
    z=read('endpoints')
    for a,b in [
        ('import torch\n',''),
        ('from .graphs import graph,collate,DMPNN','from .graphs import graph\nfrom .arrays import Encoder,collate'),
        ('from catboost import CatBoostRegressor','from .arrays import SymmetricTrees as CatBoostRegressor'),
        ('torch.set_num_threads(self.threads)',''),
        ('DMPNN.foundation().to(self.device).eval()','Encoder(meta)'),
        ('with torch.inference_mode(),threadpool_limits','with threadpool_limits'),
        ('self.encoder(collate(gs,self.device)).cpu().numpy()','self.encoder(collate(gs,self.device))'),
        ("name+'.pt'","name+'.npz'"),("name+'.cbm'","name+'.npz'")]:
        z=exact(z,a,b)
    write('endpoints',z)
    z=read('assisted').replace("'assisted.cbm'","'assisted.npz'")
    write('assisted',exact(z,'from catboost import CatBoostRegressor','from .arrays import SymmetricTrees as CatBoostRegressor'))
    z=read('predict')
    # Only the graph interface is exposed. The legacy branches require the source package.
    write('predict','from .chemistry import NAMES\nfrom .adaptive import EndpointPredictor\n'+z[z.index('ERRORS='):z.index('def archive')]+
        z[z.index('def limitations'):z.index('class Predictor')]+'''
class Predictor:
    def __init__(self,device='auto',continuation='1.4'):
        if continuation not in ('1.3','1.4',True):raise ValueError('Portable builds support 1.4 and the 1.3 comparison.')
        if continuation=='1.3':
            from .adaptive import EndpointPredictor as PredictorType
        else:
            from .revision import EndpointPredictor as PredictorType
        self.endpoint_model=PredictorType(device)
        self.version=self.endpoint_model.version
        self.device=self.tabicl_device='cpu'
        self.meta=self.endpoint_model.extension.meta if self.version=='1.4' else self.endpoint_model.model.meta
    def predict_many(self,smiles,mode=None,*,endpoint='auto'):
        if mode not in (None,'graph'):raise ValueError('Use graph mode with the portable CPU runtime.')
        return self.endpoint_model.predict_many(smiles,endpoint)
    def predict(self,smiles,mode=None,*,endpoint='auto'):
        return self.predict_many([smiles],mode,endpoint=endpoint)[0]
    def profile(self,smiles):return self.endpoint_model.profile(smiles)
'''+z[z.index('    def predict_profiles(self,smiles,endpoints=None):'):])
    z=read('cli')
    z=z.replace("['auto','cpu','cuda','mps']","['auto','cpu']").replace("['graph','fast','compact','precision']","['graph']")
    z=z.replace("['1.0','1.1','1.2','1.3','1.4']","['1.3','1.4']").replace('Default graph 1.4. Legacy fast mode uses 1.0.','Portable CPU graph 1.4 and comparison 1.3.')
    z=z.replace("revisions.add_argument('--original',action='store_true',help='Use the v1.0 checkpoint before continuation')","p.set_defaults(original=False)")
    write('cli',z)
    write('platform_utils','''from pathlib import Path
import platform
def is_macos():return False
def is_windows():return True
def default_save_dir():return Path.home()
def ui_font_families():return '"Microsoft YaHei UI","Microsoft YaHei"'
def recommended_cpu_threads():return 4
def available_device_options():return [('CPU · Windows 免安装版','cpu')]
def empty_accelerator_cache():pass
def platform_summary():return 'Windows '+platform.release()+' · x64 · 本地 CPU'
def resolve_device(device='auto'):
    if device not in ('auto','cpu'):raise ValueError('This runtime only supports CPU')
    return 'cpu','cpu'
''')
    z=read('desktop')
    i=z.index("            '提示：Apple Silicon")
    j=z.index('    def show_report',i)
    z=z[:i]+"            'Windows x64 免安装版使用 CPU。旧版模型及 GPU 选项见完整 Python 包。')\n\n"+z[j:]
    z=z.replace("ROOT/('README.zh-CN.md' if (ROOT/'README.zh-CN.md').exists() else 'README.md')","ROOT/'使用说明.txt'")
    write('desktop',z)
    for name in ['results/example-1.4.json','tools/check_desktop14.py','examples/screen74.csv','tools/portable/README.md','start_desktop.py','examples.csv','examples/measured-template.csv','ATTRIBUTION.md','licenses/CHEMELEON.txt','licenses/TABICL.txt','vendor/encoder/LICENSE',
                 'results/example-1.3.json','results/report-1.3.html','results/v13/metrics.csv','results/v13/overview.json',
                 'results/v13/comparison.zh-CN.png','results/v13/comparison.en.png','tests/test_endpoints.py']:
        p=dest/name;p.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(ROOT/name,p)
    extras=['results/report-1.4.html','tests/test_revision14.py','docs/METHODS-1.4.zh-CN.md']
    extras.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/'results/v14').glob('*') if p.is_file())
    for name in extras:
        if (ROOT/name).is_file():
            p=dest/name
            p.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/name,p)
    method=dest/'docs/METHODS-1.4.zh-CN.md'
    if method.exists():
        save(method,method.read_text(encoding='utf8').replace('[训练脚本](../research/v14/README.md)','Python 完整包中的训练脚本'))
    ver=(ROOT/'verify.py').read_text(encoding='utf8').replace('pretrained/chemeleon_mp.pt','pretrained/chemeleon_mp.npz').replace('v13/assisted.cbm','v13/assisted.npz')
    save(dest/'verify.py',ver)
    launcher='@echo off\nsetlocal\ncd /d "%~dp0"\nset "MOLASTRIA_MODEL_DIR=%~dp0.models"\nset "OMP_NUM_THREADS=4"\nset "OPENBLAS_NUM_THREADS=4"\nset "QT_PLUGIN_PATH=%~dp0runtime\\packages\\PySide6\\plugins"\n'
    save(dest/'Open MolAstria.cmd',launcher+'start "" "%~dp0runtime\\pythonw.exe" -I -B "%~dp0start_desktop.py"\n')
    save(dest/'Predict.cmd',launcher+'"%~dp0runtime\\python.exe" -I -B -X utf8 -m molsol.cli %*\nexit /b %errorlevel%\n')
    save(dest/'Check.cmd',launcher+'"%~dp0runtime\\python.exe" -I -B -X utf8 verify.py\nif errorlevel 1 goto done\n"%~dp0runtime\\python.exe" -I -B -X utf8 -m unittest discover -s tests\n:done\npause\n')
    shutil.copyfile(Path(__file__).with_name('portable-zh.txt'),dest/'使用说明.txt')
    print('Built local CPU application client',flush=True)
if __name__=='__main__':build(Path(sys.argv[1]).resolve())
