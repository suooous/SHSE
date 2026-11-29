"""One-shot read-only query: never starts, resumes, or modifies an experiment."""
import json
from io_utils import ROOT,read,now


def query():
    result=dict(queried_at=now(),run_id=ROOT.name,status_snapshot=read(ROOT/'STATUS.json') if (ROOT/'STATUS.json').exists() else None,
        engineering=read(ROOT/'ENGINEERING_VALIDATION.json') if (ROOT/'ENGINEERING_VALIDATION.json').exists() else None,
        independent_gate2=read(ROOT/'ENGINEERING_INDEPENDENT_REVIEW.json') if (ROOT/'ENGINEERING_INDEPENDENT_REVIEW.json').exists() else None,
        formal_exit=read(ROOT/'FORMAL_EXITED.json') if (ROOT/'FORMAL_EXITED.json').exists() else None,
        caution='Saved manager snapshot, not a live GPU/process probe. One primary T-F local comparison; no full-task success inference.')
    if (ROOT/'RESULTS.json').exists():
        saved=read(ROOT/'RESULTS.json')
        result['results']={k:v for k,v in saved.items() if k not in ('evidence_sha256',)}
        for c in result['results']['comparisons'].values():c.pop('source_values',None)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':query()
