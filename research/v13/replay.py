"""Run the 1.3 recipe in an isolated lab13 directory with separately provided data."""
import os,sys,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parent
APP=BASE.parent/'MolAstria-1.3'
OLD=BASE.parent/'MolAstria-1.2'
def main():
    if BASE.name!='lab13' or not (APP/'molsol/predict.py').is_file() or not (OLD/'results/history.csv').is_file():
        raise SystemExit('Use the isolated replay layout documented in README.md.')
    if (APP/'.models/v13').exists() or (BASE/'results/split.lock.json').exists():
        raise SystemExit('Refusing to modify an existing 1.3 installation or frozen experiment.')
    for name in ['cache','raw','results','logs']:(BASE/name).mkdir(exist_ok=True)
    needed=[BASE/'raw'/s for s in ['biogen.csv','lovric.csv','SolCbio3Database_v1.csv']]+[BASE/'cache/QDB257.zip']
    for f in needed:
        if not f.is_file():raise FileNotFoundError(f)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='3',MKL_NUM_THREADS='4')
    env.pop('MOLASTRIA_MODEL_DIR',None)
    nets=' '.join(k+'-'+str(seed) for seed in (137,471,923) for k in ['exact','limits','balance','polar','finger'])
    tasks=['scan.py','biogen.py','feature_extra.py','partition.py','control_geometry.py','controls.py v12','controls.py fast',
           'train.py '+nets,'kernels.py solve','kernels.py trees','extend_trees.py','blend.py','calibrate.py verify',
           'calibrate.py calibrate','evaluate.py predict','evaluate.py score','external_index.py','support.py','qdb_predict.py',
           'transfer_audit.py','physical.py train','physical.py evaluate','guard_build.py','manifest.py','local_sim.py',
           'client_check.py final','raw_parity.py','summary_data.py','architecture.py','chart.py']
    for i,command in enumerate(tasks,1):
        print(f'{i}/{len(tasks)}  {command}',flush=True)
        subprocess.run([sys.executable,'-B','-u',*command.split()],cwd=BASE,env=env,check=True)
    subprocess.run([sys.executable,'-B','verify.py'],cwd=APP,check=True,env=env)
if __name__=='__main__':main()
