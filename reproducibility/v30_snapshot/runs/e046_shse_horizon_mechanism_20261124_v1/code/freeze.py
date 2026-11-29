"""Freeze this experiment only, before any model execution."""
from io_utils import *
import ast


def freeze():
    code={str(p.resolve()):sha(p) for p in sorted((ROOT/'code').rglob('*'))
          if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.yaml','.sh','.json')}
    write(ROOT/'CODE_MANIFEST.json',code)
    assets=read(W/'runs/e041_fixed_feedback_controls_20261123_v1/ASSET_MANIFEST.json')
    for path,value in assets.items():
        assert sha(path)==value,('asset changed',path)
    write(ROOT/'ASSET_MANIFEST.json',assets)
    names=('EXPERIMENT_DESIGN.md','USER_AUTHORIZATION.md','CONFIG_FROZEN.json','JOBS.json',
           'FORMAL_JOBS.json','SMOKE_JOBS.json','ENGINEERING_JOBS.json','PLUS_TASKS.json',
           'SOURCES.json','SOURCE_AUDIT.json','SOURCE_MANIFEST.json')
    protocol={str((ROOT/name).resolve()):sha(ROOT/name) for name in names}
    write(ROOT/'PROTOCOL_MANIFEST.json',protocol)
    jobs=read(ROOT/'JOBS.json');sources=read(ROOT/'SOURCES.json')
    formal=read(ROOT/'FORMAL_JOBS.json');engineering=read(ROOT/'ENGINEERING_JOBS.json')
    smoke=read(ROOT/'SMOKE_JOBS.json')
    assert len(formal)==300 and len(sources)==300
    assert len(set(formal+engineering+smoke))==len(jobs)
    assert {jobs[k]['source_key'] for k in formal}==set(sources)
    assert sum(jobs[k]['interaction_steps_cap'] for k in formal)==17700
    assert sum(jobs[k]['plus'] for k in formal)==60
    assert all(jobs[k]['gpu']==sources[jobs[k]['source_key']]['task']%2 for k in formal)
    assert {g:sum(jobs[k]['gpu']==g and jobs[k]['load_gate'] for k in engineering) for g in (0,1)}=={0:8,1:8}
    assert sum(jobs[k]['interaction_steps_cap'] for k in engineering+smoke)<=6300
    for p in (ROOT/'code').glob('*.py'):
        ast.parse(p.read_text(),filename=str(p))
    write(ROOT/'CPU_VALIDATION.json',dict(updated=now(),passed=True,source_count=len(sources),
        formal_jobs=len(formal),formal_branch_outcomes=960,formal_reserved_steps=17700,
        engineering_jobs=len(engineering)+len(smoke),engineering_reserved_steps=sum(jobs[k]['interaction_steps_cap'] for k in engineering+smoke),
        source_audit_passed=read(ROOT/'SOURCE_AUDIT.json')['passed'],
        dynamic_engineering_passed=False,code_manifest_sha256=sha(ROOT/'CODE_MANIFEST.json'),
        protocol_manifest_sha256=sha(ROOT/'PROTOCOL_MANIFEST.json')))
    print('Frozen CPU validation',read(ROOT/'CPU_VALIDATION.json'))


if __name__=='__main__':freeze()
