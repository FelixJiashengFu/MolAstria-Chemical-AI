from base14 import *
from collections import Counter
def main():
    paths=[BASE/p for p in ('inventory.py','split.py','series.py','base14.py','plan.md','protocol.md','encode.py','lock.py')]
    graph=load(APP/'model-files.json')
    assert len(graph)==72
    for k,v in graph.items():
        if k.startswith('v13/') or k=='pretrained/chemeleon_mp.pt':
            f=APP/'.models'/k
            assert sha(f)==v['sha256']
            paths.append(f)
    for k,v in load(RES/'assay-split.json')['input_hashes'].items():
        assert sha(ROOT/k)==v,k
        paths.append(ROOT/k)
    for k,v in load(OLD/'results/split.lock.json')['hashes'].items():
        f=ROOT/k
        if f.is_file() and f.name in ('partitions.csv','desc.npy','bits.npy','graph.npy','extra_graph.npy','extra2d.npz','fit_labels.csv','cal_labels.csv','dev_labels.csv'):
            assert sha(f)==v
            paths.append(f)
    for group in ['assay','sol','thermal']:
        meta=load(RES/f'{group}-features.json')
        assert sha(RES/f'{group}-index.csv')==meta['index']
        paths.extend([RES/f'{group}-features.json',RES/f'{group}-index.csv'])
        for col,h in meta['sha'].items():
            f=C/group/(col+'.npy')
            assert sha(f)==h
            paths.append(f)
    paths.extend([OLD/'results/final-paired.csv',OLD/'results/qdb-results.csv',OLD/'results/partitions.csv',
                  NEW/'AqueousSolu.csv',RAW/'BigSolDBv2.2.csv',RAW/'MixtureSolDB.csv',
                  RES/'water-split.json',RES/'assay-split.json',RES/'curves.csv',C/'sol_labels.csv'])
    paths.extend(list(C.glob('water-*.csv')))
    used={}
    for r in list(lines(OLD/'results/partitions.csv'))+list(lines(OLD/'cache/qdb-new.csv'))+list(lines(RES/'assay-index.csv'))+list(lines(RES/'sol-index.csv'))+list(lines(RES/'thermal-index.csv')):
        part=r.get('part',r.get('split','test'))
        for col in ('taut','key'):
            assert used.setdefault((col,r[col]),part)==part,(r['key'],part,col)
    stats=Counter(v for (k,_),v in used.items() if k=='key')
    assert stats['fit']==55368 and stats['external']==2240
    freeze('inputs',paths,connectivities=stats,overlaps=0,parent='5427113dc711b836da74be43e4e9cc052bc0eb70')
    print('locked',stats)
if __name__=='__main__':main()
