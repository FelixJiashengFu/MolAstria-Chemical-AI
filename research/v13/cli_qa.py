"""Offline, raw-input release checks in clean child interpreters."""
from pathlib import Path
import sys,subprocess,os,tempfile,json,csv
BASE=Path(__file__).resolve().parent
APP=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE.parent/'MolAstria-1.3'
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','PYTHONUTF8':'1'}
env.pop('MOLASTRIA_MODEL_DIR',None)
def cli(args,code=0):
    r=subprocess.run([sys.executable,'-B','-m','molsol.cli',*map(str,args)],env=env,cwd=APP,capture_output=True,encoding='utf-8',timeout=140)
    if r.returncode!=code:raise ValueError((r.returncode,r.stderr))
    if code==0 and '--out' not in args:return json.loads(r.stdout)
    return r
def read(path):
    with path.open('r',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        checks=[]
        rows=cli(['--device','cpu','--endpoint','intrinsic','--smiles','CC(=O)Oc1ccccc1C(=O)O','--ionization','acid','--ph','3.5','--pka','3.5','--mp-c','135','--logp','1.2','--target-mg-l','100'])
        t=rows[0]
        assert t['model_version']=='1.3' and abs(t['assisted']['gse_logS']+1.8)<1e-6
        assert abs(t['scenario']['delta_logS']-.301029995664)<1e-8
        assert t['interval_vs_target']=='above'
        checks.append('S0 + pH + assisted + threshold')
        out=root/'summary.csv'
        args=['--endpoint','all','--csv','examples.csv','--out',out]
        cli(args);original=out.read_bytes()
        g=read(out);assert len(g)==30 and all(r['mode']=='graph' and r['nearest_measurement'] for r in g)
        cli(args,2)
        assert original==out.read_bytes()
        checks.append('30 endpoint results, non-overwrite')
        z=cli(['--smiles','CCO','CCO.O','CCO','--target-mg-l','2'],2)
        mixed=json.loads(z.stdout)
        assert len(mixed)==3 and mixed[1]['error']=='multiple_fragments'
        cli(['--smiles','CCO','--endpoint','intrinsic','--pka','nan','--ionization','acid','--ph','6'],2)
        cli(['--smiles','CCO','--version','1.0','--endpoint','buffer'],2)
        cli(['--smiles','CCO','--mp-c','20'],2)
        cli(['--smiles','CCO','--target-mg-l','0'],2)
        checks.append('mixed batch and invalid parameters')
        lab=root/'lab.csv'
        cli(['--csv',BASE/'cache/lab-queries.csv','--endpoint','buffer','--calibration',BASE/'cache/lab-references.csv','--out',lab,'--target-mg-l','100'])
        expected=json.loads((BASE/'cache/lab-check.json').read_text())['calibrated']
        q=read(lab)
        assert len(q)==4 and all(r['local_status']=='applied' and r['local_interval_vs_target'] for r in q)
        diff=max(abs(float(r['local_logS'])-v) for r,v in zip(q,expected))
        assert diff<.001,diff
        checks.append('calibration reproduction')
        print(json.dumps(dict(checked=checks,numeric_error=diff),ensure_ascii=False))
if __name__=='__main__':main()
