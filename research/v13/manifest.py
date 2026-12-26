from data import *
def main():
    check('model')
    check('decisions')
    prior={k:v for k,v in load(APP/'model-files.json').items() if not k.startswith('v13/')}
    assert len(prior)==43
    root=APP/'.models'
    assert all(sha256(root/name)==item['sha256'] for name,item in prior.items())
    extra={p.relative_to(root).as_posix():dict(size=p.stat().st_size,sha256=sha256(p)) for p in sorted((root/'v13').iterdir())}
    dump(APP/'model-files.json',{**prior,**extra})
    print(f'1.2 intact: {len(prior)} files. 1.3 adds {len(extra)}, {sum(i["size"] for i in extra.values())} bytes')
if __name__=='__main__':main()
