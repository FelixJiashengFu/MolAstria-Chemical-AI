"""Windowed, local-only launcher. Log fatal startup errors without input structures."""
from pathlib import Path
import os,sys,traceback
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache'/'mpl'))

def client():
    from molsol import desktop
    desktop.NOTE=('1.2 对极难溶分子有高估风险。区间以 90% 为目标。'
                  '只有 CPU 时建议先选轻量模式。')
    return desktop

if __name__=='__main__':
    if sys.stderr is None:sys.stderr=open(os.devnull,'w')
    if sys.stdout is None:sys.stdout=open(os.devnull,'w')
    try:
        raise SystemExit(client().main())
    except Exception:
        import ctypes
        p=ROOT/'logs'
        p.mkdir(exist_ok=True)
        log=p/'startup_error.txt'
        with log.open('a',encoding='utf-8') as fp:traceback.print_exc(file=fp)
        if sys.platform=='win32':
            ctypes.windll.user32.MessageBoxW(None,'无法启动，请查看 '+str(log),'MolAstria',16)
        raise
