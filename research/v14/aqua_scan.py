from inventory import *
from catalog import one,run
def main():
    src=list(lines(NEW/'AqueousSolu.csv'))
    if not (C/'aqueous-normalized.csv').is_file():run('aqueous',[(n,r['smiles solute']) for n,r in enumerate(src)])
    keys,tau,seen,res=inherited()
    for r in lines(RES/'assay-index.csv'):
        keys[r['key']]='aid';tau[r['taut']]='aid'
    catalog={r['input']:r for r in lines(C/'aqueous-normalized.csv')}
    tables=collections.Counter();new=collections.Counter();old=collections.Counter()
    for r in src:
        v=catalog.get(r['smiles solute'])
        if not v:tables['invalid']+=1;continue
        lane=keys.get(v['key'],tau.get(v['taut'],'unused')); tables[lane]+=1
        if lane=='unused':new[r['general data source']]+=1
        if lane=='raw':old[r['general data source']]+=1
    print('overlap',tables);print('new',new.most_common(20));print('archived',old.most_common(12))
if __name__=='__main__':main()
