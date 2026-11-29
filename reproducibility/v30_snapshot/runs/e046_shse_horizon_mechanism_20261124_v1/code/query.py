"""One-shot, read-only E046 progress/results query. Never controls or resumes jobs."""
from io_utils import *
import sys


def query():
    jobs = read(ROOT / 'JOBS.json')
    keys = read(ROOT / 'FORMAL_JOBS.json')
    from report import source_map, progress_value
    sources = source_map()
    models = {}
    for k in keys:
        s = sources[jobs[k]['source_key']]
        seed = str(s['seed'])
        model = models.setdefault(seed, dict(completed_sources=0, planned_sources=0, failed_sources=0, branches={}))
        model['planned_sources'] += 1
        p = ROOT / 'done' / f'{k}.json'
        if (ROOT / 'errors' / f'{k}.json').exists():
            model['failed_sources'] += 1
        if not p.exists():
            continue
        r = read(p)
        if not r.get('complete'):
            continue
        model['completed_sources'] += 1
        for name, b in r.get('branches', {}).items():
            branch = model['branches'].setdefault(name, dict(completed=0, diagnostic_success_absorptions=0, progress20_values=[]))
            branch['completed'] += 1
            branch['diagnostic_success_absorptions'] += int(bool(b.get('diagnostic_success', b.get('success_absorbed', False))))
            value = progress_value(b, 20)
            if value is not None:
                branch['progress20_values'].append(value)
    for model in models.values():
        for b in model['branches'].values():
            values = b.pop('progress20_values')
            b['mean_progress20'] = sum(values) / len(values) if values else None
    status = read(ROOT / 'STATUS.json') if (ROOT / 'STATUS.json').exists() else None
    final_path = ROOT / 'FORMAL_EXITED.json'
    final = read(final_path) if final_path.exists() else None
    result = dict(queried_at=now(), status_snapshot=status,
                  formal_completed=sum(m['completed_sources'] for m in models.values()),
                  formal_planned=len(keys), by_checkpoint=models,
                  formal_exit=final, result_file_exists=(ROOT / 'RESULTS.json').exists(),
                  caution='Local 10/20-step branches, not 350-step episode success; interim values are provisional. Status is a saved manager snapshot, not a live GPU/process probe.',
                  query_scope='Read-only saved status and completed receipts; no monitoring, process control, or resume.')
    if final is not None and (ROOT / 'RESULTS.json').exists():
        published = read(ROOT / 'RESULTS.json')
        result['published'] = {k: published[k] for k in ('complete', 'full_task_clusters', 'comparisons', 'decision', 'interaction_steps')}
    return result


if __name__ == '__main__':
    print(json.dumps(clean(query()), ensure_ascii=False, indent=2))
