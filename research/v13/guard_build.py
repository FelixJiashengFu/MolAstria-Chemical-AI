from data import *
from molsol.local_calibration import digest
def main():
    check()
    df=index()
    rows=df[df.split!='test']
    values={digest(col+'/'+v) for col in ('key','taut') for v in rows[col].unique()}
    assert not any(digest(col+'/'+v) in values for col in ('key','taut') for v in df[df.split=='test'][col].unique())
    (APP/'.models/v13/calibration-exclusions.txt').write_text('\n'.join(sorted(values))+'\n',encoding='ascii',newline='\n')
    print(len(values),'identity exclusion digests')
if __name__=='__main__':main()
