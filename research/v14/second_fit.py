"""Second measured value. All comparisons are paired on targets left after removing both anchors."""
from thermal_fit import *
from molsol.temperature import paired_estimate
def pairs(samples):
    for r in samples:
        j=int(np.argmax(np.abs(r['t']-r['ref'])))
        if abs(r['t'][j]-r['ref'])<9.999999:continue
        sel=np.arange(len(r['t']))!=j
        yield dict(r,t=r['t'][sel],v=r['v'][sel],y=r['y'][sel],other=r['t'][j],second=r['v'][j])
def second_prediction(r,slope,retain):
    return paired_estimate(r['t'],r['ref'],r['anchor'],r['other'],r['second'],slope,retain)
def pair_stat(samples,values,func=np.mean):
    d=defaultdict(list)
    for r,val in zip(samples,values):d[r['i']].append(val)
    return {k:float(func(v)) for k,v in d.items()}
def distances(r):
    return .03+np.minimum(abs(inverse_k(r['t'])-inverse_k(r['ref'])),abs(inverse_k(r['t'])-inverse_k(r['other'])))
def main():
    guard()
    ind,mat,samples,val,curv=dataset('fit')
    p=list(pairs(samples))
    meta=load(TRIAL/'thermal-model.json')
    assert meta['method']=='median' and not meta['curvature']
    stats={}
    for alpha in [-1,0.,.25,.5,.75,1.]:
        scores=[]
        for rep in range(5):
            f=make_mask(ind,rep)
            slope=np.array([np.median(val[f!=g]) for g in f])
            err=[]
            for r in p:
                q=slope[r['i']]
                pred=second_prediction(r,q,alpha) if alpha>=0 else r['anchor']+offset(q,r['t'],r['ref'],0.)
                err.append(abs(pred-r['v']).mean())
            scores.append(np.mean(list(pair_stat(p,err).values())))
        stats[str(alpha)]=float(np.mean(scores))
    chosen=min([k for k in stats if k!='-1'],key=lambda a:stats[a])
    out=dict(curves=len(p),molecules=len({r['i'] for r in p}),points=sum(len(r['t']) for r in p),
             retain=float(chosen),one_reference=stats.pop('-1'),variations=stats)
    save(RES/'thermal-pair.json',out)
    print(out)
if __name__=='__main__':main()
