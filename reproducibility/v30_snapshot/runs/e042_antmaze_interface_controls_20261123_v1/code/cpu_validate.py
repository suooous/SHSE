from io_utils import *
import py_compile

def main():
    for p in (ROOT/'code').rglob('*.py'):py_compile.compile(str(p),doraise=True)
    jobs=read(ROOT/'JOBS.json');formal=read(ROOT/'FORMAL_JOBS.json');eng=read(ROOT/'ENGINEERING_JOBS.json')
    assert len(formal)==300 and len(eng)==34
    assert {(jobs[k]['seed'],jobs[k]['task'],jobs[k]['arm']) for k in formal}=={(s,t,a) for s in (42,43,44) for t in range(50) for a in ('A1','A2')}
    assert all(j['gpu']==j['task']%2 and j['root']==42 for j in jobs.values())
    assert sum(jobs[k].get('limit',350)+5 for k in eng)==4820
    reuse=read(ROOT/'ENGINEERING_REUSE.json')['keys']
    assert len(reuse)==9 and all(read(ROOT/'done'/f'{k}.json')['reference_exact'] for k in reuse)
    failed=[read(p) for p in (ROOT/'errors').glob('ENG_SHORT_*.json')]
    assert len(failed)==6 and sum(x['steps']+5 for x in failed)==90
    assert 4820+90<=read(ROOT/'CONFIG.json')['engineering_steps_cap']
    for name in ('ASSET_MANIFEST.json','BANK_MANIFEST.json'):
        for p,h in read(ROOT/name).items():assert sha(p)==h,(name,p)
    refs=read(ROOT/'REFERENCES.json');assert len(refs)==600
    for ref in refs.values():assert sha(ref['receipt'])==ref['sha']
    for ref in read(ROOT/'BASELINES.json').values():
        assert sha(ref['receipt'])==ref['receipt_sha']
        assert sha(Path(ref['attempt'])/'witnesses/0040.pt')==ref['witness_sha']
    write(ROOT/'CPU_VALIDATION.json',dict(passed=True,updated=now(),formal=300,engineering=34,engineering_reserved_steps_including_failed=4910,asset_and_bank_bytes_verified=True,historical_receipt_hashes=600,python_compile=True))
if __name__=='__main__':main()
