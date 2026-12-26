"""Fetch only public, structure/property records from the EMBL-EBI ChEMBL API."""
import gzip, json, time, urllib.request, urllib.parse, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'raw'/'chembl'
BASE='https://www.ebi.ac.uk/chembl/api/data/'
def fetch(page, dest):
    if dest.exists():
        return json.loads(gzip.decompress(dest.read_bytes()))
    for i in range(6):
        try:
            req=urllib.request.Request(BASE+page,headers={'User-Agent':'MolAstria-local-research/1.2','Accept-Encoding':'gzip'})
            with urllib.request.urlopen(req,timeout=90) as resp:
                raw=resp.read()
                if resp.headers.get('Content-Encoding')=='gzip':raw=gzip.decompress(raw)
            data=json.loads(raw)
            dest.with_suffix('.tmp').write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))
            dest.with_suffix('.tmp').replace(dest)
            time.sleep(.25)
            return data
        except Exception as e:
            print('retry',i,page[:56],repr(e),flush=True)
            if i==5:raise
            time.sleep(2**i)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    s=fetch('status.json',OUT/'status.json.gz')
    print('ChEMBL version',s.get('chembl_db_version'),flush=True)
    az=fetch('assay/CHEMBL3301364.json',OUT/'AZ.json.gz')
    print(az['description'],flush=True)
    results={}
    for typ in ('Solubility','LogS'):
        seen=set()
        offset=0
        while True:
            qs=urllib.parse.urlencode(dict(standard_type=typ,order_by='activity_id',limit=1000,offset=offset))
            data=fetch('activity.json?'+qs, OUT/f'{typ}-{offset:06d}.json.gz')
            rows=data['activities']
            n=data['page_meta']['total_count']
            seen.update(r['activity_id'] for r in rows)
            offset+=len(rows)
            print(typ,offset,'of',n,len(seen),'unique IDs',flush=True)
            if not data['page_meta']['next']:break
            assert rows
        assert len(seen)==n
        results[typ]=n
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.gz'))}
    (OUT/'manifest.json').write_text(json.dumps(dict(counts=results,hashes=hashes,version=s),indent=2),encoding='utf8')
if __name__=='__main__':main()
