"""Freeze exact historical inputs and bounded queues before any new GPU call."""
import ast
from io_utils import *


def main():
    sources=read(ROOT/'SOURCES.json');refs=read(ROOT/'REFERENCES.json')
    manifest={};checks=[]
    old=W/'runs/e046_shse_horizon_mechanism_20261124_v1'
    frozen_code=read(old/'CODE_MANIFEST.json')
    for path,value in frozen_code.items():assert sha(path)==value,('old code drift',path)
    for key,source in sources.items():
        ref=refs[key];row=read(ref['receipt']);assert row['complete'] and not row['error']
        assert row['source_key']==key and row['seed']==source['seed'] and row['task']==source['task']
        paths=[ref[n] for n in ('receipt','plans','h2_solve','compute','first')]
        if not row['branches']['H2R']['success_absorbed'] or row['branches']['H2R']['physical_steps']>10:
            paths += [ref['R_tail'],ref['T_tail']]
        paths += [source['witness'],*source['native_solves'].values()]
        manifest[key]={str(Path(path).resolve()):sha(path) for path in paths}
        assert sha(source['witness'])==source['witness_sha256']
        assert abs(row['branches']['H2R']['progress10']-row['branches']['H2T']['progress10'])==0
        checks.append(key)
    write(ROOT/'SOURCE_MANIFEST.json',manifest)
    assets=read(old/'ASSET_MANIFEST.json')
    for path,value in assets.items():assert sha(path)==value,('asset drift',path)
    write(ROOT/'ASSET_MANIFEST.json',assets)
    source_code={path:value for path,value in frozen_code.items() if '/code/repo/' in path}
    source_code[str((W/'runtime/run.sh').resolve())]=sha(W/'runtime/run.sh')
    source_code[str((W/'runtime/activate.sh').resolve())]=sha(W/'runtime/activate.sh')
    for path in (ROOT/'code').glob('*.py'):
        ast.parse(path.read_text(),filename=str(path));source_code[str(path.resolve())]=sha(path)
    write(ROOT/'CODE_MANIFEST.json',source_code)
    files=['EXPERIMENT_DESIGN.md','USER_AUTHORIZATION.md','CONFIG_FROZEN.json','SOURCES.json','REFERENCES.json',
        'SOURCE_MANIFEST.json','ASSET_MANIFEST.json','JOBS.json','FORMAL_JOBS.json','ENGINEERING_JOBS.json']
    write(ROOT/'PROTOCOL_MANIFEST.json',{str((ROOT/name).resolve()):sha(ROOT/name) for name in files})
    jobs=read(ROOT/'JOBS.json');formal=read(ROOT/'FORMAL_JOBS.json');eng=read(ROOT/'ENGINEERING_JOBS.json')
    assert len(sources)==300 and len(formal)==300 and len(eng)==17
    assert {jobs[k]['source_key'] for k in formal}==set(sources)
    assert sum(jobs[k]['interaction_steps_cap'] for k in formal)==13500
    assert sum(jobs[k]['interaction_steps_cap'] for k in eng)<=1500
    for g in (0,1):
        rows=[jobs[k] for k in eng if jobs[k]['gpu']==g and not jobs[k].get('stop_gate')]
        assert len(rows)==8 and {sources[x['source_key']]['seed'] for x in rows}=={42,43,44}
        assert {sources[x['source_key']]['position'] for x in rows}=={'early','late'}
    write(ROOT/'CPU_VALIDATION.json',dict(updated=now(),passed=True,sources=300,formal_jobs=300,
        engineering_jobs=17,historical_source_sha_checks=len(checks),formal_reserved_steps=13500,
        engineering_reserved_steps=sum(jobs[k]['interaction_steps_cap'] for k in eng),
        source_variance_unknown=True,dynamic_engineering_passed=False,
        code_manifest_sha256=sha(ROOT/'CODE_MANIFEST.json'),protocol_manifest_sha256=sha(ROOT/'PROTOCOL_MANIFEST.json')))
    print('CPU inputs and queues frozen; no GPU calls')


if __name__=='__main__':main()
