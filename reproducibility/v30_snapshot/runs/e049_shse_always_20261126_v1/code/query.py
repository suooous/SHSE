"""Saved-file query only: no device probes, report generation or execution."""
import json
from io_utils import ROOT,read,now,clean

def optional(name):
    path=ROOT/name
    return read(path) if path.exists() else None

def snapshot():
    config=read(ROOT/'CONFIG.json');jobs=read(ROOT/'JOBS.json')
    formal={key:job for key,job in jobs.items() if job['phase']=='formal'}
    receipts=[];incomplete=[];missing=[]
    for key,job in formal.items():
        path=ROOT/'receipts'/f'{key}.json'
        if not path.exists():missing.append(key);continue
        receipt=read(path)
        if receipt.get('complete') is True and receipt.get('error') is None:receipts.append(receipt)
        else:incomplete.append(dict(key=key,error=receipt.get('error'),steps=receipt.get('steps')))
    groups={}
    for arm in config['arms']:
        per={}
        for seed in [42,43,44]:
            rows=[row for row in receipts if row['job']['arm']==arm and row['job']['seed']==seed]
            per[str(seed)]=dict(success=sum(row['success'] for row in rows),completed=len(rows),planned=50)
        groups[arm]=dict(success=sum(v['success'] for v in per.values()),completed=sum(v['completed'] for v in per.values()),planned=150,per_checkpoint=per)
    state=optional('STATUS.json');result=optional('RESULTS.json')
    return dict(queried_at=now(),experiment=config['experiment'],source='Saved files only; saved timestamps are not live process/GPU information',saved_status_at=(state or {}).get('updated'),formal_completed=len(receipts),formal_planned=len(formal),interim=len(receipts)!=len(formal),groups=groups,incomplete=incomplete,missing_count=len(missing),status=state,engineering_exit=optional('ENGINEERING_EXITED.json'),formal_exit=optional('FORMAL_EXITED.json'),results_saved_at=(result or {}).get('updated'),results_complete=(result or {}).get('complete'),comparisons=(result or {}).get('comparisons'),result_paths={name:str(ROOT/name) for name in ['RESULTS.json','RESULTS.csv','RESULTS.md','DIAGNOSTICS.json','RESEARCH_DECISION.md','ANALYSIS_zh.md'] if (ROOT/name).exists()},interpretation='Missing/incomplete are not counted as task failures; no automatic report/retry/training/next stage.')

if __name__=='__main__':print(json.dumps(clean(snapshot()),ensure_ascii=False,indent=2))
