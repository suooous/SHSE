"""Read only query: always include interim successes and native baseline."""
from io_utils import *
import json

def snapshot():
    baseline=read(W/'runs/e043_fourroom_pusht_baselines_20261123_v1/RESULTS.json')['groups'];rows=[read(p) for p in (ROOT/'receipts').glob('F_*.json')] if (ROOT/'receipts').exists() else []
    groups={}
    for g in ('fourroom_l3','pusht_l3'):
        groups[g]={'native_B':baseline[g]}
        for arm in ('FIXED','N1'):
            per={}
            for seed in (42,43,44):
                a=[v for v in rows if v['complete'] and v['job']['group']==g and v['job']['arm']==arm and v['job']['seed']==seed];n=len(a);k=sum(v['success'] for v in a)
                per[seed]=dict(success=k,completed=n,planned=50,rate=100*k/n if n else None)
            n=sum(v['completed'] for v in per.values());k=sum(v['success'] for v in per.values());groups[g][arm]=dict(success=k,completed=n,planned=150,rate=100*k/n if n else None,per_seed=per)
    state=read(ROOT/'STATUS.json') if (ROOT/'STATUS.json').exists() else None
    active={}
    for k in (state or {}).get('active',{}):
        p=ROOT/'progress'/f'{k}.json';active[k]=read(p) if p.exists() else None
    return dict(queried=now(),groups=groups,pusht_l2_strong_reference=baseline['pusht_l2'],completed=sum(v['complete'] for v in rows),planned=600,status=state,active=active,formal_exit=read(ROOT/'FORMAL_EXITED.json') if (ROOT/'FORMAL_EXITED.json').exists() else None)
if __name__=='__main__':print(json.dumps(clean(snapshot()),ensure_ascii=False,indent=2))
