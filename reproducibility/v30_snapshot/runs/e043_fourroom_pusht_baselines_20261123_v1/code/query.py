import json
from io_utils import *
def main():
    status=read(ROOT/'STATUS.json') if (ROOT/'STATUS.json').exists() else {'phase':'not_started'}
    jobs=read(ROOT/'JOBS.json');receipts=[read(p) for p in (ROOT/'receipts').glob('*.json')] if (ROOT/'receipts').exists() else []
    formal=[r for r in receipts if r['job']['phase']=='formal' and r['complete']]
    active={}
    for k,p in status.get('active',{}).items():
        f=ROOT/'progress'/f'{k}.json';active[k]=read(f) if f.exists() else p
    text=dict(queried=now(),historical_status=status,active_progress=active,formal_completed=len(formal),formal_planned=450,engineering_completed=sum(r['job']['phase']=='engineering' and r['complete'] for r in receipts),engineering_validation=read(ROOT/'ENGINEERING_VALIDATION.json') if (ROOT/'ENGINEERING_VALIDATION.json').exists() else None,formal_exit=read(ROOT/'FORMAL_EXITED.json') if (ROOT/'FORMAL_EXITED.json').exists() else None)
    print(json.dumps(clean(text),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
