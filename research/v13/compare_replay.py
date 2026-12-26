"""Cross-run audit, without modifying either fitted checkpoint or using rerun scores for selection."""
from summary_data import *
def table(f):
    with f.open(encoding='utf-8-sig',newline='') as inp:return list(csv.DictReader(inp))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare():
    replica=ROOT/'verify13-replay/lab13'
    previous=BASE
    assert digest(previous/'results/partitions.csv')==digest(replica/'results/partitions.csv')
    x=table(PUB/'metrics.csv')
    y=table(ROOT/'verify13-replay/MolAstria-1.3/results/v13/metrics.csv')
    assert [a['panel'] for a in x]==[a['panel'] for a in y]
    out=[]
    for a,b in zip(x,y):
        assert a['n']==b['n'] and a['endpoint']==b['endpoint']
        def n(q,k):return float(q[k])
        out.append(dict(panel=a['panel'],name=a['name'],n=a['n'],primary_mae=n(a,'mae13'),retrained_mae=n(b,'mae13'),
                    difference=n(b,'mae13')-n(a,'mae13'),primary_coverage=n(a,'coverage13'),retrained_coverage=n(b,'coverage13'),
                    primary_width=n(a,'width13'),retrained_width=n(b,'width13')))
    save(PUB/'reproduction.csv',out)
    pairs=[]
    for name,col in [('final-paired','v13'),('qdb-results','logS')]:
        a=table(RES/f'{name}.csv')
        b=table(replica/'results'/f'{name}.csv')
        assert len(a)==len(b)
        for u,v in zip(a,b):
            assert u['key']==v['key'] and abs(float(u['y'])-float(v['y']))<1e-10
            pairs.append(abs(float(u[col])-float(v[col])))
    def effective(d):
        return {p.stem:json.loads(p.with_suffix('.json').read_text())['best']['epoch'] for p in sorted((d/'candidates').glob('*.pt'))}
    def trees(d):return [json.loads((d/'candidates'/f'tree{k}x.json').read_text())['best']['trees'] for k in (6,7)]
    def assisted(d):return json.loads((d/'results'/'physical-report.json').read_text())['assisted']['mae']
    info=dict(panels=len(x),n=len(pairs),partition_sha256=digest(RES/'partitions.csv'),same_epochs=sum(effective(BASE)[k]==v for k,v in effective(replica).items()),
        primary_trees=trees(BASE),replayed_trees=trees(replica),mean_abs_prediction_change=mean(pairs),
        max_abs_prediction_change=max(pairs),max_abs_panel_mae_change=max(abs(z['difference']) for z in out),
        primary_assisted_mae=assisted(BASE),replayed_assisted_mae=assisted(replica))
    print(info,flush=True)
    for row in out:print(row['panel'],round(row['primary_mae'],4),round(row['retrained_mae'],4))
    for p in [RES/'reproduction.json',PUB/'reproduction.json']:p.write_text(json.dumps(info,indent=2),encoding='utf-8')
    return info
if __name__=='__main__':compare()
