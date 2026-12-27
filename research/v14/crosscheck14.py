"""Independent metric and publication audit of the frozen study, without changing the predictor."""
from base14 import *
from scipy.stats import spearmanr
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
import re,subprocess
def main():
    for lock in ('inputs','choice','probability','calibration','final'):check(lock)
    public=APP/'results/v14'
    report=load(public/'assay-report.json')
    config=load(V14/'model.json')
    parameters=config['calibration']
    trial=load(public/'inventory.json')
    controls=list(lines(RES/'matched.csv'))
    rows=0;checks=0;maxerr=0.
    for v in controls:
        tag=v['id'];base=load(TRIAL/(tag+'.json'))['parent']
        assert load(TRIAL/(base+'.json'))['zero_step_max']==0.
        assert load(TRIAL/(base+'.json'))['change_l2']>0.
        assert v['warm']!=v['cold']
        assert sha(V13/(v['origin']+'.pt'))==load(V13/'model.json')['sha256'][v['origin']+'.pt']
        assert load(BASE/'controls'/(tag+'.json'))['architecture']==load(TRIAL/(tag+'.json'))['architecture']
    for lane in ['test','external']:
        truths=assay_rows(lane)
        scores=dict(np.load(C/('blind-'+lane+'.npz')))
        assert scores['keys'].tolist()==[r['key'] for r in truths]
        rows+=len(truths)
        mw=np.array([float(r['mw']) for r in truths])
        mass=np.array([float(r['mg_L']) for r in truths])
        rel=np.array([r['relation'] for r in truths])
        data=report[lane]
        for j,t in enumerate([1,10,30]):
            determinate=((rel=='=')|((rel=='>')&(mass>=t))|((rel=='<')&(mass<=t)))&(mw*.150>=t)&(mw*.0001<=t)
            y=(((mass>=t)&(rel=='='))|((mass>=t)&(rel=='>')))[determinate]
            item=data['thresholds'][str(t)]
            for k,score in [('model',scores['logits'][:,j]),('kinetic',scores['old_kinetic']+np.log10(mw)),('auto',scores['old_auto']+np.log10(mw)),
                            ('matched',scores['matched'][:,j]),('continued',scores['continued'][:,j]),('only',scores['only'][:,j])]:
                p=score[determinate]
                stats={'auc':roc_auc_score(y,p),'ap':average_precision_score(y,p)}
                if k=='model':
                    prob=expit(p*parameters['probability']['slope']+parameters['probability']['offsets'][j])
                    stats.update(brier=brier_score_loss(y,prob),nll=log_loss(y,prob))
                for name,b in stats.items():
                    err=float(abs(item[k][name]-b));checks+=1
                    maxerr=max(maxerr,err)
                    assert err<2.e-5,(lane,t,k,name,err)
        u=mass*1.e3/mw
        legal=(rel=='=')|((rel=='<')&(u<=3))|((rel=='>')&(u>=140))
        assert len(u[legal])==data['q']['known']
        q=np.log10(u[legal].clip(3.,140.))
        pred=scores['point'][legal]
        for name,v in [('mae',abs(q-pred).mean()),('rmse',np.mean((q-pred)**2)**.5),('spearman',spearmanr(q,pred).statistic)]:
            err=abs(v-data['q']['model'][name]);maxerr=max(maxerr,err);checks+=1
            assert err<3.e-5,(lane,name,v,data['q']['model'][name])
    # Archive-level checks of every result presented as observed rather than developmental.
    for f in (APP/'research/v14').glob('*.py'):
        if (BASE/f.name).is_file():assert sha(f)==sha(BASE/f.name),f
    assert all(sha(f)==sha(RES/f.name) for f in public.glob('*.csv') if (RES/f.name).exists())
    files=load(APP/'model-files-1.4.json')
    assert len(files)==19 and len(trial['networks'])==12
    for k,h in files.items():assert sha(APP/'.models'/k)==h['sha256']
    summary=dict(heldout_assay_inputs=rows,independently_recomputed_metrics=checks,max_difference=float(maxerr),
                 paired_restarts=len(controls),initial_replay_checks_passed=6,selected_states=12,
                 frozen_model=sha(V14/'model.json'),inherited_weights_preserved=True)
    print(summary);save(RES/'metric-check.json',summary)
if __name__=='__main__':main()
