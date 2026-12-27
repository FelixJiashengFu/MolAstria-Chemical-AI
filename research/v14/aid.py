"""Download official PubChem data in chunks. Only publicly listed SIDs belonging to this assay are requested."""
from pathlib import Path
import urllib.request as url,urllib.parse,json,csv,io,time,gzip,re,hashlib,sys
OUT=Path(__file__).resolve().parent/'raw'
BASE='https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1996/'
NCATS='https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1645848/'
def request(u,body=None):
    time.sleep(.45)
    req=url.Request(u,headers={'User-Agent':'MolAstria research 1.4','Accept-Encoding':'gzip'},data=body)
    with url.urlopen(req,timeout=70) as r:
        b=r.read()
        return gzip.decompress(b) if r.getheader('Content-Encoding')=='gzip' else b
def main():
    OUT.mkdir(exist_ok=True)
    for file,addr in [('aid1996.json',BASE+'description/JSON'),('ncats.json',NCATS+'description/JSON'),
                      ('ncats.csv',NCATS+'CSV')]:
        if not (OUT/file).exists():(OUT/file).write_bytes(request(addr))
    out=OUT/'aid1996.csv.gz'
    if out.exists():return
    p=OUT/'aid1996-sids.json'
    if not p.exists():p.write_bytes(request(BASE+'sids/JSON'))
    z=json.loads(p.read_bytes())
    print('listing fields',list(z),flush=True)
    ids=[str(n) for n in z['InformationList']['Information'][0]['SID']]
    print('SIDs',len(ids),flush=True)
    for step in [5000,200]:
        merged=io.StringIO()
        total=set()
        for i in range(0,len(ids),step):
            batch=ids[i:i+step]
            payload=urllib.parse.urlencode(dict(sid=','.join(batch))).encode()
            cache=OUT/f'aid1996-{step}-{i}.data'
            for rep in range(3):
                try:
                    raw=cache.read_bytes() if cache.exists() else (request(BASE+'CSV',payload) if step>200 else request(BASE+'CSV?'+payload.decode()))
                    reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
                    assert 'Solubility at pH 7.4_Qualifier_Mean' in reader.fieldnames,reader.fieldnames[:4]
                    records=[r for r in reader if r['PUBCHEM_SID']]
                    assert set(r['PUBCHEM_SID'] for r in records)==set(batch)
                    if not cache.exists():cache.write_bytes(raw)
                    break
                except Exception as e:
                    print('retry',i,step,str(e)[:240],flush=True)
                    if rep==2 and step==200:raise
                    time.sleep(2+rep)
            else:break
            if not total:
                w=csv.DictWriter(merged,fieldnames=reader.fieldnames);w.writeheader()
            w.writerows(records)
            total.update(batch)
            if not i%5000:print('Obtained',len(total),'/',len(ids),flush=True)
        if total==set(ids):
            out.write_bytes(gzip.compress(merged.getvalue().encode(),mtime=0))
            print(out.name,'SIDs',len(total),flush=True)
            return
    raise ValueError('Retrieval incomplete')
if __name__=='__main__':main()
