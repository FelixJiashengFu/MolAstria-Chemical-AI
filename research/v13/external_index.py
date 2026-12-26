"""Read external structures only. Lock the inference file before unmasking the outcome column."""
from data import *
from scan import normalize,read
from zipfile import ZipFile
def main():
    z=ZipFile(C/'QDB257.zip')
    df=index()
    old=merge=[tab(OLD/'results/history.csv'),tab(OLD/'results/split.csv'),tab(OLD/'results/protected.csv'),df]
    out=[]
    for f in z.namelist():
        if not f.endswith('daylight-smiles'):continue
        s=z.read(f).decode().strip()
        info=normalize(s)
        if not info:continue
        sm,k,sc,t,mw=info
        out.append(dict(ref=f.split('/')[1],smiles=sm,key=k,scaffold=sc,taut=t,mw=mw))
    table=pd.DataFrame(out)
    print('Parsed',len(out),'unique keys',table.key.nunique())
    data=table.drop_duplicates('taut').drop_duplicates('key').copy()
    for name,d in [('any old',pd.concat(old)),*[(a,g) for a,g in df.groupby('split')]]:
        print(name,'matches',len(data[data.key.isin(d.key)|data.taut.isin(d.taut)]))
    pp=pd.concat(old)
    unseen=data[~data.key.isin(pp.key)&~data.taut.isin(pp.taut)].copy()
    print('QDB novel',len(unseen),unseen.mw.describe())
    table.to_csv(C/'qdb-inventory.csv',index=False)
    unseen.to_csv(C/'qdb-new.csv',index=False)
if __name__=='__main__':main()
