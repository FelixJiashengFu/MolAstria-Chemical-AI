"""Manual local experiment runner. Each stage exits before the next claims RAM/VRAM."""
import os,sys,subprocess,datetime,platform
from pathlib import Path
from argparse import ArgumentParser
ROOT=Path(__file__).resolve().parents[1]
STAGES={
 'history':'snapshot','water':'water','curate':'curate','geometry':'features geometry',
 'replay':'continue_nn','encode':'features encode','lock':'features lock',
 'trees':'trees','neural':'continue_nn new','kernel':'kernel',
 'baseline-dev':'panels dev','dev':'develop dev','choose':'selection',
 'baseline-cal':'panels cal','cal':'develop cal','freeze':'calibrate',
 'baseline-test':'panels test','forecast':'evaluate infer','score':'evaluate'}
def main():
    if os.environ.get('MOLASTRIA_MODEL_DIR') or (ROOT/'research').exists() or (ROOT/'.models/v12/model.json').exists():
        raise SystemExit('Use a new 1.1 experiment folder with MOLASTRIA_MODEL_DIR unset. See research/README.md.')
    p=ArgumentParser()
    p.add_argument('--start',choices=list(STAGES),default='history')
    p.add_argument('--end',choices=list(STAGES),default='score')
    args=p.parse_args()
    assert not sys.flags.optimize,'Run in normal Python mode to preserve validation assertions.'
    for opt,val in dict(PYTHONUTF8='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='6',
                        MKL_NUM_THREADS='6',PYTHONDONTWRITEBYTECODE='1').items():os.environ[opt]=val
    (ROOT/'logs').mkdir(exist_ok=True)
    order=list(STAGES)
    assert order.index(args.start)<=order.index(args.end)
    for key in order[order.index(args.start):order.index(args.end)+1]:
        mod,*args2=STAGES[key].split()
        name=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+key+'.txt'
        print('Stage',name,flush=True)
        with (ROOT/'logs'/name).open('x',encoding='utf8') as log:
            with subprocess.Popen([sys.executable,'-B','-u','-m','training.'+mod,*args2],cwd=ROOT,
                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace') as child:
                for msg in child.stdout:
                    print(msg,end='',flush=True)
                    log.write(msg)
                    log.flush()
                status=child.wait()
        if status:raise SystemExit(f'Stopped at {key} (code {status}). See {name}.')
    print('Stages complete',flush=True)
if __name__=='__main__':main()
