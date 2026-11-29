"""E049 engineering acceptance: schedule/isolation/logging gates, never outcome gates."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from io_utils import ROOT, digest, load, now, read, sha, storage, write


def event_checks(events, arm, steps):
    native = [e for e in events if e['kind'] == 'native']
    side = [e for e in events if e['kind'] == 'midpoint']
    assert native, 'no native plan records'
    assert all(e['physical_step']%10 == 0 or not e['eligible'] for e in native)
    assert all(e['selected'] == 'native' for e in native)
    assert len({e['physical_step'] for e in native}) == len(native)
    by_start = {}
    for e in side:
        t, start = e['physical_step'], e['window_start']
        assert e['side_restored'] and e['selected'] == 'side'
        assert e['horizon'] == 1 and e['level'] == 2
        assert t in (start, start+10) and start%20 == 0
        assert e['deadline'] == e['target_nominal_step'] == start+20
        assert e['prediction_step'] == t+10
        assert e['remaining_to_goal_deadline'] == start+20-t
        assert e['window_position'] == ('start' if t == start else 'midpoint')
        assert e['native_full_chain_retained'] is True
        assert e['execution_steps'] == 10 and e['terminal_cost_last_n'] == 1
        assert e['upper_output']['actions'].shape[1:] == (1, 4)
        assert e['output']['actions'].shape[1:] == (2, 40)
        assert torch.equal(e['upper_input']['goal_embed_0'], e['target'])
        assert digest(e['upper_input']['goal_embed_0']) == e['goal_hash']
        assert e['upper_input']['dense_upper_goal_projection'] is True
        assert e['upper_input']['goal_embed_0_level'] == 3
        assert e['lower_input']['dense_upper_goal_projection'] is False
        assert e['lower_input']['goal_embed_0_level'] == 2
        assert torch.equal(e['lower_input']['goal_embed_0'],
            e['upper_output']['predictions']['predicted_embed_0'][:, 1:2])
        assert [v['level'] for v in e['compute']] == [2, 1]
        assert [v['horizon'] for v in e['compute']] == [1, 2]
        previous = by_start.setdefault(start, e['goal_hash'])
        assert e['goal_hash'] == previous, 'goal refreshed within committed20 window'
        if arm == 'ALT':
            assert t == start+10
        elif arm == 'ALWAYS':
            assert e['schedule'] == 'ALWAYS'
        else:
            raise AssertionError('B must never execute side')
    if arm == 'B':
        assert not side
    elif steps >= 20:
        assert any(e['physical_step'] == 10 for e in side), 'no legal first midpoint side'
        if arm == 'ALWAYS':
            assert any(e['physical_step'] == 0 for e in side), 'no first boundary side'
            zero = next(e for e in side if e['physical_step'] == 0)
            ten = next(e for e in side if e['physical_step'] == 10)
            assert zero['goal_hash'] == ten['goal_hash']
            assert zero['upper_input']['goal_action'] is None or torch.equal(
                zero['upper_input']['goal_action'], ten['upper_input']['goal_action'])
    # Every eligible slot of each schedule must actually execute, not only log eligibility.
    actual = {e['physical_step'] for e in side}
    for e in native:
        t = e['physical_step']
        if e['eligible'] and (arm == 'ALWAYS' or (arm == 'ALT' and t%20 == 10)):
            assert t in actual, ('eligible slot not executed', arm, t)
    return dict(native_calls=len(native), side_chains=len(side),
        side_solver_calls=2*len(side), changed_actions=sum(e['changed_action'] for e in side))


def assert_trace_equal(first, second, fields=('states', 'actions', 'flags', 'input_hashes')):
    for field in fields:
        assert digest(first[field]) == digest(second[field]), ('native/reference mismatch', field)


def main():
    jobs = read(ROOT/'JOBS.json')
    engine = {k:j for k,j in jobs.items() if j['phase'] == 'engineering'}
    rows, checked = {}, []
    full_times, full_sizes = [], []
    for key, job in engine.items():
        receipt = read(ROOT/'receipts'/f'{key}.json')
        assert receipt['job'] == job
        rows[key] = receipt
        out = Path(receipt['attempt'])
        trace = load(out/'trajectory.pt')
        assert len(trace['actions']) == len(trace['flags']) == receipt['steps']
        assert len(trace['states']) == receipt['steps']+1
        if job.get('expected_stop'):
            assert not receipt['complete'] and receipt['error'] and receipt['steps'] == job['stop_at']
            continue
        assert receipt['complete'] and receipt['error'] is None
        assert receipt['steps'] == job.get('limit', 350)
        assert len(trace['input_hashes']) == receipt['steps']
        assert sha(out/'trajectory.pt') == receipt['trajectory_sha']
        events = load(out/'SHSE_EVENTS.pt')
        if job.get('raw_native'):
            assert not events
            checks = dict(native_calls=0, side_chains=0, side_solver_calls=0, changed_actions=0)
        else:
            checks = event_checks(events, job['arm'], receipt['steps'])
            assert checks['side_chains'] == receipt['side_calls']
        side_rows = [r for r in trace['solves'] if r['branch'] == 'midpoint']
        assert len(side_rows) == checks['side_solver_calls']
        for solvepath in sorted((out/'solves').glob('*.pt')):
            solve = load(solvepath)
            assert len(solve['costs']) == len(solve['grad_norms']) > 0
            assert np.isfinite(solve['grad_norms']).all()
            assert set((0,1)).issubset(solve['snapshots'])
            if solve['branch'] == 'midpoint':
                assert solve['level'] in (1,2) and solve['physical_step']%10 == 0
                assert max(solve['grad_norms']) > 1e-8
                assert solve['initial'].shape[1] == 100
                expected = (1,4) if solve['level'] == 2 else (2,40)
                assert solve['initial'].shape[2:] == expected
                if solve['level'] == 2:
                    assert solve['input']['dense_upper_goal_projection']
                    assert solve['input']['goal_embed_0_level'] == 3
        if not job.get('raw_native'):
            process = load(out/'identity.pt')['process']
            for event in [e for e in events if e['kind'] == 'midpoint']:
                t = event['physical_step']
                n = min(10, receipt['steps']-t)
                if n <= 0:
                    continue
                selected = event['output']['actions'].reshape(1,10,-1).numpy()
                if 'action' in process:
                    selected = np.asarray([process['action'].inverse_transform(selected[:,i]) for i in range(10)])
                else:
                    selected = selected.transpose(1,0,2)
                assert np.array_equal(selected[:n], trace['actions'][t:t+n]), ('selected actions not executed',key,t)
        size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if receipt['steps'] == 350 and not job.get('raw_native'):
            full_times.append(receipt['elapsed'])
            full_sizes.append(size)
        checked.append(dict(key=key, steps=receipt['steps'], **checks, bytes=size, elapsed=receipt['elapsed']))
    # Three checkpoints must all demonstrate the same schedule and the ALT/native prefix.
    schedule_checks = []
    for seed in (42,43,44):
        chosen = {arm:next((r for k,r in rows.items() if r['job']['arm']==arm and r['job']['seed']==seed
            and r['job']['task']==0 and not r['job'].get('raw_native') and not r['job'].get('expected_stop')),None)
            for arm in ('B','ALT','ALWAYS')}
        assert all(chosen.values()), ('missing three-arm engineering',seed)
        b = load(Path(chosen['B']['attempt'])/'trajectory.pt')
        a = load(Path(chosen['ALT']['attempt'])/'trajectory.pt')
        w = load(Path(chosen['ALWAYS']['attempt'])/'trajectory.pt')
        for field,n in [('states',11),('actions',10),('input_hashes',11)]:
            assert digest(b[field][:n]) == digest(a[field][:n]), ('ALT changed first native10',seed,field)
        assert digest(b['states'][:1]) == digest(w['states'][:1]), ('different initial state',seed)
        assert b['input_hashes'][0] == w['input_hashes'][0]
        schedule_checks.append(dict(seed=seed, ALT_first_native10_exact=True, ALWAYS_same_initial_input=True))
    # Full untouched B and frozen historical ALT reference gates (not success based).
    full_b = next(r for r in rows.values() if r['job']['arm']=='B' and r['job']['seed']==42
                  and r['job']['task']==0 and not r['job'].get('raw_native') and r['steps']==350)
    raw_b = next(r for r in rows.values() if r['job'].get('raw_native') and r['steps']==350)
    assert_trace_equal(load(Path(full_b['attempt'])/'trajectory.pt'), load(Path(raw_b['attempt'])/'trajectory.pt'))
    full_alt = next(r for r in rows.values() if r['job']['arm']=='ALT' and r['job']['seed']==42
                    and r['job']['task']==0 and r['steps']==350)
    references = read(ROOT/'HISTORICAL_ENGINEERING_REFERENCES.json')
    historical = references['ALT:42:0']
    assert sha(historical['receipt']) == historical['receipt_sha']
    previous = read(historical['receipt'])
    assert_trace_equal(load(Path(full_alt['attempt'])/'trajectory.pt'), load(Path(previous['attempt'])/'trajectory.pt'))
    # Full ALWAYS checks terminal/skip fallbacks beyond early engineering windows.
    full_always = next(r for r in rows.values() if r['job']['arm']=='ALWAYS' and r['job']['seed']==42
                       and r['job']['task']==0 and r['steps']==350)
    always_events = load(Path(full_always['attempt'])/'SHSE_EVENTS.pt')
    assert any(e['kind']=='native' and not e['eligible'] for e in always_events), 'missing terminal/skip fallback evidence'
    controls = sum(r['steps'] for r in rows.values())
    initializations = sum(r['initialization_steps'] for r in rows.values())
    cfg = read(ROOT/'CONFIG.json')
    assert controls <= cfg['engineering_max_steps']
    assert full_times and full_sizes
    time_proxy = 3*450*max(full_times)/16 + 2*max(full_times)
    storage_proxy = 1.5*450*max(full_sizes)
    formal_seconds = float(cfg.get('formal_seconds', cfg.get('formal_time_budget_seconds', 86400)))
    assert time_proxy < formal_seconds, 'formal phase wall-time feasibility'
    assert storage()+storage_proxy < cfg['storage_max_bytes'], 'formal storage feasibility'
    hist = [json.loads(line) for line in (ROOT/'STATUS_HISTORY.jsonl').read_text().splitlines()]
    assert any(h.get('phase')=='engineering' and len(h.get('active',{}))==16 for h in hist), 'not16 loaded workers'
    result = dict(updated=now(), passed=True, engineering_control_steps=controls,
        engineering_initialization_steps=initializations, checks=checked, coupling=schedule_checks,
        baseline_full_trajectory_exact=True, ALT_historical_full_trajectory_exact=True,
        ALWAYS_full_fallbacks=True, stop_saved=any(j.get('expected_stop') for j in engine.values()),
        load_workers=16, formal_time_proxy_seconds=time_proxy,
        formal_storage_proxy_bytes=storage_proxy, manifest_sha=sha(ROOT/'CODE_MANIFEST.json'),
        scientific_effectiveness_reviewed=False, formal_started=False)
    write(ROOT/'ENGINEERING_VALIDATION.json',result)
    (ROOT/'ENGINEERING_VALIDATION.md').write_text('# E049工程验收'+chr(10)*2+json.dumps(result,ensure_ascii=False,indent=2)+chr(10))
    print(json.dumps({k:result[k] for k in ['passed','engineering_control_steps','engineering_initialization_steps','load_workers']}))


if __name__ == '__main__':
    main()
