"""Export the selected 1.4 states, verify the development replay, and freeze model choices."""
from panels14 import *
from devstudy import pool,auc,rank
from molsol.local_calibration import digest
from molsol.screen_math import quantile
from molsol.readouts14 import scale_for
from scipy.optimize import lsq_linear
import shutil,hashlib
def prepare():
    guard()
    V14.mkdir(exist_ok=True)
    sets=load(RES/'groups.json')
    blend=load(RES/'legacy-selection.json')
    meta=dict(version='1.4',target_coverage=.90,rdkit=load(V13/'model.json')['rdkit'],
              parent_norm=sha(V13/'norm.npz'),parent_bank=sha(V13/'bank.npz'),
              features=NAMES,continued=sets['law'],assay_only=sets['single'],
              n_structures=55368,n_samples=56511,screen_fit=35355,
              route=dict(slope=1.25,offset=-.6),
              screen=dict(tree_weight=.1,direct_weight=.1,continued_weight=.5,tail_probability=.10,
                          thresholds=[1.,10.,30.],measure='mg/L',response='log10(clip(µmol/L,3,140))',
                          source='PubChem AID 1996',medium='PBS pH 7.4, 2% DMSO'),
              thermal=dict(load(TRIAL/'thermal-model.json'),retain=load(RES/'thermal-pair.json')['retain']),
              transfer={k:dict(weight=blend[t]['weight'],protect=blend[t]['protect'],gains=[.6,2.5])
                        for k,t in [('literature','solution'),('buffer','buffer'),('kinetic','kinetic')]})
    assert len(meta['continued'])==len(meta['assay_only'])==6
    for tag in [*meta['continued'],*meta['assay_only'],'boost-center','route','thermal-fit']:
        src=TRIAL/(tag+'.npz')
        if tag.startswith(('law','only')):
            state=dict(np.load(src))
            models={k:v for k,v in state.items() if not k.endswith('num_batches_tracked')}
            np.savez_compressed(V14/src.name,**models)
        else:shutil.copyfile(src,V14/src.name)
    with np.load(C/'aux-fit.npz') as a:
        assert meta['assay_only']==a['heads'].tolist()
        bridge=dict(v=a['v'])
    assert len(bridge['v'])==load(V13/'model.json')['n_exact']
    for name,j in INDEX.items():
        with np.load(TRIAL/f'kernel-{TASKS[j]}.npz') as z:
            bridge[name]=np.column_stack((z['v6-r18'],z['v25-r18']))
    np.savez_compressed(V14/'bridge.npz',**bridge)
    fit=[r for r in lines(RES/'assay-index.csv') if r['part']=='fit']
    ix=[int(r['idx']) for r in fit]
    packed=np.load(C/'assay/b.npy',mmap_mode='r')[ix]
    meta['screen']['mw_01_99']=np.percentile([float(r['mw']) for r in fit],[1,99]).tolist()
    np.savez_compressed(V14/'screen-support.npz',packed=packed,keys=np.array([r['key'] for r in fit],dtype='S14'),
                        cid=np.array([int(r['cid']) for r in fit],dtype='int64'),
                        scaffolds=np.array(sorted({hashlib.sha256(r['scaffold'].encode()).hexdigest() for r in fit}),dtype='S64'))
    exclusions={digest(col+'/'+r[col]) for r in lines(RES/'assay-index.csv')
                if r['part'] in ('fit','dev','prob','interval') for col in ('key','taut')}
    (V14/'calibration-exclusions.txt').write_bytes(('\n'.join(sorted(exclusions))+'\n').encode('ascii'))
    meta['sha256']={f.name:sha(f) for f in sorted(V14.iterdir()) if f.name!='model.json'}
    return meta
def regress_scale(a,err):
    prior=np.array([.065,.65,.32,.16,.075,.035,.12,.04])
    reg=np.array([.25,.2,.18,.21,.23,.35,.38,.38])
    fit=lsq_linear(np.vstack([a,np.diag(np.sqrt(len(a)*reg))]),
        np.r_[err.clip(0,2.8),prior*np.sqrt(len(a)*reg)],
        bounds=([.02,.20,.10,.03,.025,0.,0.,0.],[.5,1.65,1.6,.75,.5,.25,.55,.30]))
    assert fit.success
    return fit.x.tolist()
def develop():
    meta=prepare()
    engine=Readouts(parent_model(),V14,meta)
    parent=engine.base
    meta['scales']={};meta['risk']={}
    comparisons={}
    oldrows=history('dev')
    out=for_rows(export_panel('legacy','dev',engine),oldrows)
    np.savez(C/'dev-legacy.npz',**out)
    y=np.array([r['y'] for r in oldrows])
    levels=np.load(OLD/'cache/dev_ensemble.npz')['point']
    for name,mask in task_masks(oldrows).items():
        feat=out[name+'_features'][mask]
        pred=out[name+'_pred'][mask]
        ref=y[mask];err=pred-ref
        coef=regress_scale(feat,abs(err))
        meta['scales'][name]=coef
        meta['risk'][name]=float(np.quantile(scale_for(feat,coef),.8))
        previous=out[name+'_previous'][mask]
        cp=dict(n=len(ref),mae=float(abs(err).mean()),baseline=float(abs(previous-ref).mean()),rho=rank(ref,pred),
                baseline_rho=rank(ref,previous),tail=float(abs(err[ref<=-5]).mean()),baseline_tail=float(abs(previous-ref)[ref<=-5].mean()))
        if name in INDEX:
            k=np.load(TRIAL/f'kernel-{TASKS[INDEX[name]]}-dev.npz')
            expected=(k['v6-r18']+k['v25-r18'])/2
            cp['aux_max_error']=float(abs(expected-out[name+'_secondary'][mask]).max())
            assert cp['aux_max_error']<.0004,cp
            if name=='literature':cp['public_auto']=float(abs(out['old_auto'][mask]-ref).mean())
        print(name,cp,flush=True)
        comparisons[name]=cp
    rows=assay_rows('dev')
    out=for_rows(export_panel('assay','dev',engine),rows)
    np.savez(C/'dev-screen.npz',**out)
    q,known,y,mw=assay_labels(rows)
    expected=pool(meta['continued']+meta['assay_only'])
    logits=expected['logits']
    logits+=.1*(np.load(TRIAL/'boost-center-dev.npy')-logits[:,1])[:,None]
    point=.90*quantile(expected['mass'],.50)+.10*expected['q']
    compare=dict(auc=auc(y[:,1],out['logits'][:,1]),parent_kinetic=auc(y[:,1],out['old_kinetic']+np.log10(mw)),
                 n=len(q),q_mae=float(abs(out['point']-q).mean()),point_max=float(abs(out['point']-point).max()),
                 logit_max=float(abs(logits-out['logits']).max()),logit_mean=float(abs(logits-out['logits']).mean()))
    print('screen',compare,flush=True)
    assert compare['point_max']<.0005 and compare['logit_max']<.03 and compare['logit_mean']<.00005,compare
    comparisons['screen']=compare
    save(RES/'development.json',comparisons)
    save(RES/'configuration.json',meta)
def seal():
    guard()
    meta=load(RES/'configuration.json')
    check('inputs')
    assert all(sha(V14/k)==v for k,v in meta['sha256'].items())
    paths=[RES/'inputs.lock.json',*sorted([f for f in V14.iterdir() if f.name!='model.json'])]
    paths += [BASE/f for f in ('learn14.py','thermal_fit.py','second_fit.py','second.md','boost14.py','distribution.md',
                    'distribution_fit.py','graph_data.py','atom_fit.py','single_fit.py','bridge_fit.py','devstudy.py','parent14.py',
                    'route.py','select_assay.py','select_transfer.py','panels14.py','deploy_fit.py','calibration.py','decision.md')]
    paths += [APP/'molsol'/f for f in ('screen_math.py','transfer14.py','temperature.py','readouts14.py','endpoint_nets.py','endpoint_math.py','endpoint_kernel.py','chemistry.py','graphs.py')]
    paths += [RES/f for f in ('training.csv','groups.json','dev-ensembles.csv','route-dev.csv','legacy-blend.csv','legacy-kernels.csv',
                    'legacy-selection.json','thermal-fit.json','thermal-cv.csv','thermal-pair.json','configuration.json','development.json')]
    paths += [TRIAL/(f+'.npz') for f in load(RES/'groups.json')['cold_rank']]
    paths += [G for G in sorted(TRIAL.glob('*.json'))]
    paths += [C/'atom/fit.json',C/'atom/dev.json']
    freeze('choice',paths,selected='fusion',source='1.3.0',temperature=meta['thermal']['method'],n_fitted=len(list(lines(RES/'training.csv'))))
    print('Frozen model choices',len(paths),flush=True)
if __name__=='__main__':seal() if 'seal' in sys.argv else develop()
