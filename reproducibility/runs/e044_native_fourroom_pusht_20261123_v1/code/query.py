"""Read-only progress AND success counts, including incomplete groups."""
from io_utils import *
import json,os

def main():
    rows=[read(p) for p in (ROOT/'receipts').glob('F_*.json')] if (ROOT/'receipts').exists() else []
    groups={}
    for g in ('fourroom_l3','pusht_l3','pusht_l2'):
        per={}
        for seed in (42,43,44):
            a=[r for r in rows if r['complete'] and r['job']['group']==g and r['job']['seed']==seed];n=len(a);k=sum(r['success'] for r in a)
            per[seed]=dict(success=k,completed=n,planned=50,success_rate=100*k/n if n else None)
        n=sum(v['completed'] for v in per.values());k=sum(v['success'] for v in per.values())
        groups[g]=dict(success=k,completed=n,planned=150,success_rate=100*k/n if n else None,per_seed=per)
    status=read(ROOT/'STATUS.json') if (ROOT/'STATUS.json').exists() else None
    active={}
    for key,v in (status or {}).get('active',{}).items():
        p=ROOT/'progress'/f'{key}.json';active[key]=read(p) if p.exists() else v
    print(json.dumps(clean(dict(queried=now(),groups=groups,formal_completed=sum(v['completed'] for v in groups.values()),formal_planned=450,status=status,active=active,formal_exit=read(ROOT/'FORMAL_EXITED.json') if (ROOT/'FORMAL_EXITED.json').exists() else None,results=read(ROOT/'RESULTS.json') if (ROOT/'RESULTS.json').exists() else None)),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
