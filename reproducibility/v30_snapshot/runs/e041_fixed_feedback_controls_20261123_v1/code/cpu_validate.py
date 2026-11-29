from io_utils import *
import ast,py_compile

def main():
 for p in (ROOT/'code').rglob('*.py'):py_compile.compile(str(p),doraise=True)
 jobs=read(ROOT/'JOBS.json');formal=read(ROOT/'FORMAL_JOBS.json');eng=read(ROOT/'ENGINEERING_JOBS.json');cfg=read(ROOT/'CONFIG.json')
 assert len(formal)==750 and len(set(formal))==750
 assert {(jobs[k]['seed'],jobs[k]['task'],jobs[k]['arm']) for k in formal}=={(s,t,a) for s in (42,43,44) for t in range(50) for a in ('N2','N1','O2','R1','P1')}
 assert all(jobs[k]['gpu']==jobs[k]['task']%2 and jobs[k]['root']==42 for k in jobs)
 assert sum(jobs[k].get('limit',41 if jobs[k].get('stop_gate') else 350)+5 for k in eng)<=cfg['engineering_steps_cap']
 assert 750*355+cfg['engineering_steps_cap']==cfg['total_physical_steps_cap']
 for p,h in read(ROOT/'ASSET_MANIFEST.json').items():assert sha(p)==h
 for p,h in read(ROOT/'BANK_MANIFEST.json').items():assert sha(p)==h
 for r in read(ROOT/'REFERENCES.json').values():assert sha(r['receipt'])==r['sha']
 assert len(read(ROOT/'REFERENCES.json'))==450
 source=(ROOT/'code/commitment.py').read_text();assert "('N2','O2')" in source and "self.decision_used=True" in source
 write(ROOT/'CPU_VALIDATION.json',dict(passed=True,updated=now(),formal_jobs=750,engineering_jobs=len(eng),engineering_reserved_steps=sum(jobs[k].get('limit',41 if jobs[k].get('stop_gate') else 350)+5 for k in eng),assets_and_banks_hash_checked=True,historical_receipts=450,python_compile=True))
 print(read(ROOT/'CPU_VALIDATION.json'))
if __name__=='__main__':main()
