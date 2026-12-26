"""Retrospective, descriptive screening behavior. No model fitting or threshold selection."""
from summary_data import RES,PUB,ORDER,NAMES,read,save,stats,math
def midrank(a):
    result=[0.]*len(a)
    index=sorted(range(len(a)),key=a.__getitem__)
    i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[index[j]]==a[index[i]]:j+=1
        for k in range(i,j):result[index[k]]=.5*(i+j+1)
        i=j
    return result
def summarize():
    data=read('final-paired.csv')
    q=read('qdb-results.csv')
    for r in q:r.update(panel='qdb',v13=r['logS'],half13=float(r['upper90'])-float(r['logS']),half12=float(r['upper12'])-float(r['v12']))
    rows=[]
    for k,panel in enumerate(ORDER):
        cohort=[r for r in data+q if r['panel']==panel]
        y=list(map(lambda r:float(r['y']),cohort))
        n=len(cohort)
        for ver in ('12','13'):
            point=[float(r['v'+ver]) for r in cohort]
            half=[float(r['half'+ver]) for r in cohort]
            corr=stats.correlation(midrank(point),midrank(y))
            for value in (1,10,100):
                tr=[math.log10(value)-3.-math.log10(float(r['mw'])) for r in cohort]
                above=[i for i in range(n) if point[i]-half[i]>tr[i]]
                below=[i for i in range(n) if point[i]+half[i]<tr[i]]
                fa=sum(y[i]<tr[i] for i in above)
                fb=sum(y[i]>=tr[i] for i in below)
                calls=len(above)+len(below)
                rows.append(dict(panel=panel,name=NAMES[k],model='1.'+ver[-1],threshold_mg_L=value,n=n,
                    measured_at_or_above=sum(a>=b for a,b in zip(y,tr)),above=len(above),below=len(below),
                    overlaps=n-calls,above_but_lower=fa,below_but_met=fb,decision_fraction=calls/n,
                    error_fraction_when_separated=(fa+fb)/calls if calls else None,spearman_logS=corr))
    save(PUB/'screening.csv',rows)
    return rows
if __name__=='__main__':
    for r in summarize():
        if r['threshold_mg_L']==10 and r['panel'] in ('biogen','recent','aq_cbio'):print(r)
