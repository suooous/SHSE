"""Bounded E059 queue. No retries, sample changes, or automatic scientific next stage."""
from io_utils import *
import fcntl
import signal
import shutil
import subprocess
import sys
import traceback


def main():
    phase = sys.argv[1]
    assert phase in ('engineering', 'formal')
    for name in ('done', 'errors', 'attempts', 'logs', 'progress', 'workers'):
        (ROOT / name).mkdir(exist_ok=True)
    with (ROOT / 'CONTROLLER.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify()
        for filename in ('DESIGN_REVIEW_CLOSURE.json', 'IMPLEMENTATION_REVIEW.json', 'CPU_VALIDATION.json'):
            assert read(ROOT / filename)['passed'], filename
        cfg = read(ROOT / 'CONFIG.json')
        if cfg.get('start_epoch') is None:
            start = time.time()
            cfg.update(start_epoch=start, deadline_epoch=start + cfg['total_wall_seconds'],
                       engineering_deadline_epoch=start + cfg['engineering_wall_seconds'])
            write(ROOT / 'CONFIG.json', cfg)
        if phase == 'formal':
            assert read(ROOT / 'ENGINEERING_VALIDATION.json')['passed']
            assert read(ROOT / 'ENGINEERING_INDEPENDENT_REVIEW.json')['passed']
        keys = read(ROOT / f'{phase.upper()}_JOBS.json')
        jobs = read(ROOT / 'JOBS.json')
        assert all(jobs[k]['phase'] == phase for k in keys)
        assert len(keys) == len(set(keys))
        assert not (ROOT / f'{phase.upper()}_STARTED.json').exists(), 'No automatic resume/retry'
        assert not any((ROOT / folder / f'{k}.json').exists() for k in keys for folder in ('done', 'errors'))
        assert all(int(jobs[k]['interaction_steps_cap']) > 0 for k in keys)
        write(ROOT / f'{phase.upper()}_STARTED.json', dict(updated=now(), pid=os.getpid(), keys=keys))
        pending, active, failure, last = list(keys), {}, None, 0

        def receipt(k):
            found = [ROOT / folder / f'{k}.json' for folder in ('done', 'errors')
                     if (ROOT / folder / f'{k}.json').exists()]
            assert len(found) <= 1, ('duplicate receipt', k)
            return read(found[0]) if found else None

        def attempt_rows():
            return [read(p) for p in (ROOT / 'attempts').glob('*/*/result.json')]

        def charged_rows():
            rows = attempt_rows()
            finished = {r['job']['key'] for r in rows}
            for path in (ROOT / 'progress').glob('*.json'):
                k = path.stem
                if k in jobs and k not in finished:
                    progress = read(path)
                    rows.append(dict(job=jobs[k], interaction_steps=int(progress.get('interaction_steps', 0))))
            return rows

        def used():
            return sum(int(r['interaction_steps']) for r in charged_rows())

        def phase_used():
            return sum(int(r['interaction_steps']) for r in charged_rows()
                       if r['job']['phase'] == phase)

        def cap(k):
            return int(jobs[k]['interaction_steps_cap'])

        def reserved(extra=None, only_phase=False):
            rows = charged_rows()
            value = sum(int(r['interaction_steps']) for r in rows
                        if not only_phase or r['job']['phase'] == phase)
            charged = {r['job']['key']: int(r['interaction_steps']) for r in rows}
            value += sum(cap(k) - charged.get(k, 0) for k in active)
            return value + (cap(extra) if extra is not None else 0)

        def status(state):
            value = dict(updated=now(), state=state, phase=phase, manager_pid=os.getpid(),
                         pending=len(pending), active={k: dict(pid=v['p'].pid, gpu=jobs[k]['gpu'],
                                                               source_key=jobs[k].get('source_key'))
                                                      for k, v in active.items()},
                         completed=sum((ROOT / 'done' / f'{k}.json').exists() for k in keys),
                         planned=len(keys), interaction_steps=used(),
                         reserved_interaction_steps=reserved(), phase_interaction_steps=phase_used(),
                         storage_gib=storage() / 2**30, failure=failure,
                         deadline_epoch=cfg['deadline_epoch'], workers_per_gpu=cfg['workers_per_gpu'])
            write(ROOT / 'STATUS.json', value)
            with (ROOT / 'STATUS_HISTORY.jsonl').open('a') as f:
                f.write(json.dumps(clean(value), ensure_ascii=False) + '\n')

        def guard():
            if (ROOT / 'STOP').exists():
                raise InterruptedError('STOP')
            deadline = cfg['deadline_epoch'] if phase == 'formal' else min(
                cfg['deadline_epoch'], cfg['engineering_deadline_epoch'])
            assert time.time() <= deadline, 'fixed deadline'
            assert storage() <= cfg['max_storage_gib'] * 2**30, 'storage cap'
            assert shutil.disk_usage(ROOT).free >= cfg['reserve_gib'] * 2**30, 'disk reserve'
            assert reserved() <= cfg['total_physical_steps_cap'], 'reserved total interaction cap'
            if phase == 'engineering':
                assert reserved(only_phase=True) <= cfg['engineering_steps_cap'], 'engineering interaction cap'
            else:
                assert reserved(only_phase=True) <= cfg['formal_physical_steps_cap'], 'formal interaction cap'
            for k, value in active.items():
                elapsed = time.time() - value['start']
                assert elapsed <= cfg['worker_timeout_seconds'], ('worker timeout', k)
                pp = ROOT / 'progress' / f'{k}.json'
                if elapsed > cfg.get('first_event_seconds', 900):
                    assert pp.exists() and time.time() - pp.stat().st_mtime <= cfg.get('first_event_seconds', 900), ('stale progress', k)
                if pp.exists():
                    progress = read(pp)
                    assert int(progress.get('interaction_steps', 0)) <= cap(k), ('worker exceeded cap', k)

        def stop(signum, frame):
            raise InterruptedError(f'manager signal {signum}')

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            while pending or active:
                guard()
                for k, value in list(active.items()):
                    rc = value['p'].poll()
                    if rc is None:
                        continue
                    value['log'].close()
                    del active[k]
                    r = receipt(k)
                    assert r is not None, ('missing receipt', k, rc)
                    assert int(r['interaction_steps']) <= cap(k), ('receipt exceeds cap', k)
                    if jobs[k].get('stop_gate'):
                        assert not r['complete'] and r.get('error'), ('stop gate', k, r)
                        assert int(r['interaction_steps']) == int(jobs[k]['stop_at_interactions']), ('stop count', k)
                    else:
                        assert rc == 0 and r['complete'] and not r.get('error'), (k, rc, r.get('error'))
                for gpu in (0, 1):
                    while sum(jobs[k]['gpu'] == gpu for k in active) < cfg['workers_per_gpu']:
                        k = next((k for k in pending if jobs[k]['gpu'] == gpu), None)
                        if k is None:
                            break
                        assert reserved(k) <= cfg['total_physical_steps_cap'], 'dispatch exceeds total interaction cap'
                        if phase == 'engineering':
                            assert reserved(k, only_phase=True) <= cfg['engineering_steps_cap'], 'dispatch exceeds engineering cap'
                        else:
                            assert reserved(k, only_phase=True) <= cfg['formal_physical_steps_cap'], 'dispatch exceeds formal cap'
                        pending.remove(k)
                        log = (ROOT / 'logs' / f'{k}.log').open('x')
                        env = {**os.environ, 'E059_ROOT': str(ROOT), 'HJEPA_GPU': str(gpu),
                               'PYTHONHASHSEED': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
                        cmd = ['bash', str(W / 'runtime/run.sh'), str(PYTHON), '-u',
                               str(ROOT / 'code/worker.py'), k]
                        p = subprocess.Popen(cmd, env=env, cwd=W, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        active[k] = dict(p=p, log=log, start=time.time())
                        write(ROOT / 'workers' / f'{k}.json', dict(job=k, pid=p.pid, gpu=gpu,
                                                                  launched=now(), start_epoch=time.time(), command=cmd))
                if time.time() - last >= 30:
                    status('running')
                    last = time.time()
                time.sleep(2)
            if phase == 'formal':
                from report import publish
                publish()
        except BaseException as exc:
            failure = repr(exc)
            traceback.print_exc()
        finally:
            for value in active.values():
                if value['p'].poll() is None:
                    try:
                        os.killpg(value['p'].pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for value in active.values():
                try:
                    value['p'].wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(value['p'].pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    value['p'].wait()
                value['log'].close()
            active.clear()
            if phase == 'formal' and failure:
                try:
                    from report import publish
                    publish()
                except BaseException as exc:
                    write(ROOT / 'REPORT_ERROR.json', dict(updated=now(), error=repr(exc)))
            status('failed' if failure else 'completed')
            write(ROOT / f'{phase.upper()}_EXITED.json', dict(updated=now(), failure=failure))
            try:
                from sync_records import sync
                sync(phase + ('_failed' if failure else '_completed'))
            except BaseException as exc:
                write(ROOT / 'RECORD_SYNC_ERROR.json', dict(updated=now(), error=repr(exc)))
        if failure:
            raise RuntimeError(failure)


if __name__ == '__main__':
    main()
