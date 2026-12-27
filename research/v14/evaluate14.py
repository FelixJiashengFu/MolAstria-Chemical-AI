"""Freeze all decisions and scripts, then compute the retained evaluations without refitting."""
from panels14 import *
import assay_score,legacy_score,thermal_score
from stats14 import auc_boot,avg_precision,auc
def precheck():
    scores=np.array([.5,.5,.2,.7,.3,.6])
    lab=np.array([0,1,0,1,0,1])
    assert abs(auc(lab,scores)-8.5/9)<1.e-9
    assert abs(avg_precision(lab,scores)-(1+1+.75)/3)<1.e-9
    both,ci=auc_boot(list('abczde'),lab,{'model':scores,'continued':scores,'matched':scores})
    assert max(map(abs,ci))==0.
    print('Synthetic tied-score checks pass',flush=True)
    import ast
    for f in BASE.glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
def freeze_final():
    if (RES/'final.lock.json').exists():raise FileExistsError('Already frozen')
    precheck()
    for lock in ('inputs','choice','probability','calibration'):check(lock)
    controls=list(lines(RES/'matched.csv'))
    assert len(controls)==6
    assert [r['id'] for r in controls]==load(V14/'model.json')['continued']
    for item in controls:
        assert item['cold']==sha(BASE/'controls'/(item['id']+'.npz'))
    paths=[BASE/f for f in ('matched.py','stats14.py','assay_score.py','thermal_score.py','legacy_score.py','evaluate14.py')]
    paths.extend([RES/'matched.csv',*sorted((BASE/'controls').glob('*.json')),*[BASE/'controls'/(v['id']+'.npz') for v in controls]])
    paths+=list(sorted(V14.iterdir()))+[RES/(k+'.lock.json') for k in ('choice','inputs','probability','calibration')]
    paths += [OLD/'results/final-paired.csv',OLD/'results/qdb-results.csv',RES/'calibration.json',RES/'probability.json']
    for source in ('screen_math.py','transfer14.py','temperature.py','readouts14.py','endpoint_nets.py','endpoint_math.py','endpoint_kernel.py','chemistry.py','graphs.py'):
        paths.append(APP/'molsol'/source)
    freeze('final',paths,candidate=sha(V14/'model.json'),experiments='AID, external NCATS, legacy regression, extra SolProp, water series',
           paired_scaffold_replicates=2000,heldout_scoring_started=False)
    print('Frozen scoring inputs',len(paths),flush=True)
def evaluate(panels):
    for lock in ('inputs','choice','probability','calibration','final'):check(lock)
    engine=Readouts(parent_model(),V14)
    methods=dict(assay=assay_score.run,legacy=legacy_score.run,thermal=thermal_score.run)
    for task in panels:methods[task](engine)
    print('Finished',panels,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='final':freeze_final()
    elif sys.argv[1]=='precheck':precheck()
    else:evaluate(sys.argv[1:])
