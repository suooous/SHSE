"""E048/E049 saved-evidence reporting. No model, environment or job execution."""
import csv
from pathlib import Path

from io_utils import ROOT, load, now, read, sha, write

CONFIG = read(ROOT/'CONFIG.json')
ARMS = tuple(CONFIG['arms'])
EXPERIMENT = CONFIG['experiment']
SEEDS = (42, 43, 44)
COMPARISONS = tuple(tuple(v) for v in CONFIG['comparisons'])
CANDIDATES = {int(k):int(v) for k,v in CONFIG.get('candidate_counts', {'1':25,'2':200} if EXPERIMENT=='E048' else {'1':100,'2':100,'3':400}).items()}


def iterations(value):
    if isinstance(value, (list, tuple)):
        return sum(iterations(v) for v in value)
    if hasattr(value, 'tolist'):
        return iterations(value.tolist())
    return int(value)


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def evidence(receipt):
    """Count native and restored side solves from retained trajectory rows."""
    attempt = Path(receipt['attempt'])
    trace_path = attempt/'trajectory.pt'
    events_path = attempt/'SHSE_EVENTS.pt'
    problems = []
    result = dict(solve_calls=0, native_calls=0, midpoint_calls=0,
                  optimizer_updates=0, candidate_updates=0, candidate_evaluations=0,
                  native_solver_seconds=0., midpoint_solver_seconds=0.,
                  changed_midpoints=0, saved_midpoint_events=0,
                  all_midpoints_restored=None, evidence_missing=[], fixed_tail_selected=0, side_start_windows=0, side_midpoint_windows=0)
    if trace_path.exists():
        expected_sha = receipt.get('trajectory_sha')
        if expected_sha and sha(trace_path) != expected_sha:
            problems.append('trajectory SHA mismatch')
        trace = load(trace_path)
        actual_steps = int(receipt.get('steps', 0))
        if len(trace.get('actions', [])) != actual_steps or len(trace.get('flags', [])) != actual_steps:
            problems.append('trajectory action/flag length differs from physical steps')
        if len(trace.get('states', [])) != actual_steps+1:
            problems.append('trajectory state length differs from physical steps plus initial state')
        if len(trace.get('input_hashes', [])) != actual_steps:
            problems.append('trajectory input-hash length differs from physical steps')
        if receipt.get('complete') is True and receipt['job']['phase']=='formal' and actual_steps != 350:
            problems.append('formal complete receipt does not contain 350 control steps')
        success_from_trace = int(any(bool(flag[0]) for flag in trace.get('flags', [])))
        if receipt.get('complete') is True and success_from_trace != int(receipt['success']):
            problems.append('receipt success differs from trajectory termination flags')
        for row in trace.get('solves', []):
            branch = row.get('branch', 'native')
            n = iterations(row.get('n_iters', []))
            seconds = float(row.get('seconds', 0.))
            level = int(row['level'])
            result['solve_calls'] += 1
            result['optimizer_updates'] += n
            candidate_count=int(row.get('num_samples', CANDIDATES[level]))
            optimized_count=int(row.get('optimized_candidates',candidate_count-1 if EXPERIMENT=='E048' and receipt['job']['arm']=='G' and branch=='midpoint' else candidate_count))
            result['candidate_updates'] += n * optimized_count
            result['candidate_evaluations'] += (n+1)*candidate_count
            if branch == 'midpoint':
                result['midpoint_calls'] += 1
                result['midpoint_solver_seconds'] += seconds
            else:
                result['native_calls'] += 1
                result['native_solver_seconds'] += seconds
        del trace
    else:
        problems.append('trajectory missing')
    if events_path.exists():
        events = load(events_path)
        midpoints = [e for e in events if e.get('kind') == 'midpoint']
        result['saved_midpoint_events'] = len(midpoints)
        result['fixed_tail_selected'] = sum(bool((event.get('fixed_tail') or {}).get('selected')) for event in midpoints)
        result['side_start_windows'] = sum(event.get('window_position')=='start' for event in midpoints)
        result['side_midpoint_windows'] = sum(event.get('window_position')=='midpoint' for event in midpoints)
        result['changed_midpoints'] = sum(bool(e.get('changed_action')) for e in midpoints)
        result['all_midpoints_restored'] = all(e.get('side_restored') is True for e in midpoints)
        if result['all_midpoints_restored'] is not True:
            problems.append('midpoint persistent-state restoration failed')
        selected = [e for e in midpoints if e.get('side_computed', e.get('output') is not None and e.get('horizon') is not None)]
        if len(selected) != int(receipt.get('side_calls', 0)):
            problems.append('side call/event count mismatch')
        if result['midpoint_calls'] != len(selected)*(2 if EXPERIMENT=='E049' else 1):
            problems.append('side solve/event count mismatch')
    else:
        problems.append('midpoint events missing')
    result['evidence_missing'] = problems
    return result


def comparison(rows, first, second, ready):
    import numpy as np
    index = {(r['arm'], r['checkpoint_seed'], r['task']): r for r in rows if r['complete']}
    pairs = []
    for seed in SEEDS:
        for task in range(50):
            a, b = index.get((first, seed, task)), index.get((second, seed, task))
            if a is not None and b is not None:
                pairs.append((seed, task, a['success']-b['success']))
    values = [p[2] for p in pairs]
    result = dict(first=first, second=second, primary=(first, second)==COMPARISONS[0],
        completed_pairs=len(pairs), planned_pairs=150,
        rescues=sum(v == 1 for v in values), losses=sum(v == -1 for v in values),
        per_checkpoint={str(seed): dict(
            completed_pairs=sum(s == seed for s, t, v in pairs),
            rescues=sum(s == seed and v == 1 for s, t, v in pairs),
            losses=sum(s == seed and v == -1 for s, t, v in pairs),
            net_success=sum(v for s, t, v in pairs if s == seed)) for seed in SEEDS},
        delta_pp=100*sum(values)/len(values) if values else None,
        ci95_pp=None, interval_status='withheld until all 450 formal jobs complete and required evidence passes')
    if ready:
        assert len(pairs) == 150
        task_means = np.asarray([sum(v for s, t, v in pairs if t == task)/3. for task in range(50)])
        rng = np.random.default_rng(20261126)
        picks = rng.integers(0, 50, size=(10000, 50))
        samples = 100*task_means[picks].mean(axis=1)
        result.update(ci95_pp=np.percentile(samples, [2.5, 97.5]).tolist(),
                      interval_status='unadjusted 95% task-cluster percentile bootstrap; three fixed checkpoints retained')
    return result


def decision(complete, comparisons):
    if not complete:
        return 'INCOMPLETE_NO_PROMOTION', '面板或必需证据未齐，缺失不作失败，不自动重试/训练/扩样。'
    primary=comparisons['-'.join(COMPARISONS[0])]
    native=comparisons['-'.join(COMPARISONS[1])]
    lo,hi=primary['ci95_pp']
    if lo>0 and native['ci95_pp'][0]>0 and primary['delta_pp']>=5 and native['delta_pp']>=5:
        return 'POSITIVE_CANDIDATE_REQUIRES_COST_AND_SCIENTIFIC_REVIEW', '相对匹配对照及原生均有预定实用正向信号，仍须成本/独立确认；自动报告不是科学晋升。'
    if hi<0:
        return 'STOP_THIS_IMPLEMENTATION', '主要比较区间全负，停止晋升此版；不自动训练补救。'
    if native['delta_pp']<=0:
        return 'NO_NATIVE_NET_BENEFIT_ESTABLISHED', '相对原生未有正向点净收益，不能以胜过较弱对照晋升；完整区间及成本保留。'
    if hi<5:
        return 'LIMIT_PRACTICAL_CLAIM', '主要比较95%上界低于预定5pp关注幅度，降低实用收益投入，不称等效或严格零效应。'
    return 'UNRESOLVED_CLOSE_AT_FIXED_BUDGET', '区间仍含有意义收益/损失或未同时满足晋升标准，固定预算收口，不追显著扩样。'


def main():
    jobs = read(ROOT/'JOBS.json')
    formal = {key: job for key, job in jobs.items() if job['phase'] == 'formal'}
    rows, evidence_rows, missing, failures = [], {}, [], []
    all_receipts = []
    for path in sorted((ROOT/'receipts').glob('*.json')):
        all_receipts.append(read(path))
    for key, job in sorted(formal.items()):
        path = ROOT/'receipts'/f'{key}.json'
        if not path.exists():
            missing.append(key)
            continue
        receipt = read(path)
        assert receipt['job'] == job, ('receipt identity differs from frozen job', key)
        complete = receipt.get('complete') is True and receipt.get('error') is None
        if not complete:
            failures.append(dict(key=key, error=receipt.get('error'), steps=receipt.get('steps')))
        row = dict(key=key, arm=job['arm'], checkpoint_seed=int(job['seed']), task=int(job['task']),
            complete=complete, success=int(receipt['success']) if complete else None,
            steps=int(receipt.get('steps', 0)), initialization_steps=int(receipt.get('initialization_steps', 0)),
            seconds=float(receipt.get('elapsed', receipt.get('seconds', 0.))),
            side_calls=int(receipt.get('side_calls', 0)), eligible=int(receipt.get('eligible', 0)),
            intervened=bool(receipt.get('intervened')), native_seconds=float(receipt.get('native_seconds', 0.)),
            side_seconds=float(receipt.get('side_seconds', 0.)), receipt_sha=sha(path),
            trajectory_sha=receipt.get('trajectory_sha'), error=receipt.get('error'))
        rows.append(row)
        evidence_rows[key] = evidence(receipt)
    fields = ['key', 'arm', 'checkpoint_seed', 'task', 'complete', 'success', 'steps',
              'initialization_steps', 'seconds', 'side_calls', 'eligible', 'intervened',
              'native_seconds', 'side_seconds', 'receipt_sha', 'trajectory_sha', 'error']
    temporary = ROOT/'RESULTS.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ROOT/'RESULTS.csv')
    completed = [r for r in rows if r['complete']]
    evidence_problems = {key: v['evidence_missing'] for key, v in evidence_rows.items() if v['evidence_missing']}
    complete = len(completed) == len(formal) == 450 and not evidence_problems
    groups = {}
    for arm in ARMS:
        subset = [r for r in completed if r['arm'] == arm]
        count, wins = len(subset), sum(r['success'] for r in subset)
        groups[arm] = dict(success=wins, completed=count, planned=150,
            success_rate=100*wins/count if count else None,
            per_checkpoint={str(seed): dict(
                success=sum(r['success'] for r in subset if r['checkpoint_seed'] == seed),
                completed=sum(r['checkpoint_seed'] == seed for r in subset), planned=50) for seed in SEEDS},
            control_steps=sum(r['steps'] for r in subset),
            elapsed_worker_seconds=sum(r['seconds'] for r in subset),
            side_calls=sum(r['side_calls'] for r in subset),
            intervened_episodes=sum(r['intervened'] for r in subset),
            retained_compute={field: sum(evidence_rows[r['key']][field] for r in subset) for field in (
                'solve_calls', 'native_calls', 'midpoint_calls', 'optimizer_updates', 'candidate_updates', 'candidate_evaluations', 'fixed_tail_selected', 'side_start_windows', 'side_midpoint_windows',
                'native_solver_seconds', 'midpoint_solver_seconds', 'changed_midpoints')})
    comparisons = {f'{a}-{b}': comparison(rows, a, b, complete) for a, b in COMPARISONS}
    status, explanation = decision(complete, comparisons)
    accounting = dict(
        receipt_control_steps=sum(int(r.get('steps', 0)) for r in all_receipts),
        receipt_initialization_steps=sum(int(r.get('initialization_steps', 0)) for r in all_receipts),
        formal_control_steps=sum(r['steps'] for r in rows),
        engineering_control_steps=sum(int(r.get('steps', 0)) for r in all_receipts if r['job']['phase']=='engineering'),
        scope='All saved receipts, including incomplete/STOP engineering attempts; active jobs without receipts are not included',
        wall_clock_note='Sum of worker elapsed seconds is not experiment wall clock or isolated deployment latency',
        compute_note='Native plus midpoint solves counted from trajectory.solves; side solves are absent from restored native solve_records. Candidate updates exclude E048 fixed fallback slot; candidate cost evaluations include final evaluation but exclude selected-output rollout; neither is FLOPs.')
    summary = dict(updated=now(), experiment=EXPERIMENT, complete=complete,
        formal_panel_complete=len(completed)==450, completed=len(completed), planned=450,
        missing=missing, failures=failures, evidence_problems=evidence_problems,
        groups=groups, comparisons=comparisons, accounting=accounting,
        statistics=dict(primary='-'.join(COMPARISONS[0]), secondary=['-'.join(v) for v in COMPARISONS[1:]], confidence=.95,
            correction='none; three single-comparison intervals, no joint guarantee',
            bootstrap_draws=10000, bootstrap_seed=20261126,
            independent_unit='50 task clusters; all three fixed checkpoints retained within task',
            scope='Official previously exposed benchmark, L2 method validation, not independent new-task confirmation'),
        decision_status=status, new_training=0, automatic_next_stage=False,
        scientific_independent_review_passed=False)
    write(ROOT/'RESULTS.json', summary)
    cases = {}
    by_identity = {(r['arm'], r['checkpoint_seed'], r['task']): r for r in completed}
    for first, second in COMPARISONS:
        selected_cases = {'rescued': None, 'lost': None}
        for seed in SEEDS:
            for task in range(50):
                a, b = by_identity.get((first, seed, task)), by_identity.get((second, seed, task))
                if a is None or b is None:
                    continue
                label = 'rescued' if a['success'] > b['success'] else 'lost' if a['success'] < b['success'] else None
                if label and selected_cases[label] is None:
                    selected_cases[label] = dict(checkpoint_seed=seed, task=task,
                        first_key=a['key'], second_key=b['key'], selection='first by fixed checkpoint/task order; descriptive case, not prevalence')
        cases[f'{first}-{second}'] = selected_cases
    write(ROOT/'DIAGNOSTICS.json', dict(updated=now(), per_job=evidence_rows,
        problems=evidence_problems, accounting=accounting,
        paired_cases=cases,
        privileged_state_used_for_planning=False,
        unresolved=dict(causal_failure_attribution='unknown; requires retained solve/state audit',
            local_target_actual_residual='not recomputed by this completion report',
            physical_oracle='unknown for unexecuted candidates')))
    lines = ['# '+EXPERIMENT+' AntMaze官方任务完整结果', '',
        f"{summary['updated']}，完整{len(completed)}/450；状态{status}。", '',
        '|方法|42|43|44|总体|已完成成功率|', '|---|---|---|---|---|---|']
    for arm in ARMS:
        group = groups[arm]
        cells = [f"{group['per_checkpoint'][str(s)]['success']}/{group['per_checkpoint'][str(s)]['completed']}" for s in SEEDS]
        rate = f"{group['success_rate']:.2f}%" if group['success_rate'] is not None else '未知'
        lines.append('|'+ '|'.join([arm, *cells, f"{group['success']}/{group['completed']}", rate])+'|')
    lines.extend(['', '|配对比较|有效配对|差值pp|救回/丢失|95%单项区间pp|', '|---|---|---|---|---|'])
    for key, value in comparisons.items():
        delta = f"{value['delta_pp']:+.2f}" if value['delta_pp'] is not None else '未知'
        ci = '[%+.2f,%+.2f]' % tuple(value['ci95_pp']) if value['ci95_pp'] is not None else '正式未齐，暂不计算'
        lines.append(f"|{key}|{value['completed_pairs']}/150|{delta}|{value['rescues']}/{value['losses']}|{ci}|")
    lines.extend(['', explanation, '',
        CONFIG['interpretation'],
        '缺失/失败不按任务失败计入分母；未齐结果仅描述已完成回合，可能有完成顺序选择偏差。三checkpoint不是150个独立任务；区间不提供三比较联合错误保证。', '',
        f"已落盘总控制{accounting['receipt_control_steps']}步，初始化{accounting['receipt_initialization_steps']}步。工程与正式分开，完整成本见RESULTS.json。侧计算计入trajectory.solves，不从已恢复原生solve_records漏算。", '',
        '自动报告没有加载模型或执行新环境步。结果待独立科学复核，不自动训练、重试、扩样或进入下一阶段。'])
    atomic_text(ROOT/'RESULTS.md', '\n'.join(lines)+'\n')
    atomic_text(ROOT/'RESEARCH_DECISION.md', '# '+EXPERIMENT+' 自动收口后的待复核研究判断'+chr(10)*2+
        f"{summary['updated']}；{status}\n\n{explanation}\n\n"+
        CONFIG['interpretation']+' 官方面板不是独立新任务确认，自动报告不是独立审查。'+chr(10)*2+
        '推翻条件：配对/模型/目标/RNG错误拒绝受影响结论；可靠实用原生净收益才讨论独立确认；任何后续不自动执行。'+chr(10))
    analysis = ['# '+EXPERIMENT+' 自动证据摘要（科学复核待完成）', '', explanation, '',
        '观察事实：完整任务计数、配对效应及成本见RESULTS；native与midpoint求解均来自trajectory.solves，不能从finally恢复后的原生solve_records计算总预算。', '',
        CONFIG['interpretation']+' 局部目标更近或cost更小不能代替完整任务成功；未执行候选真实后果未知。', '',
        '案例按checkpoint/task固定顺序选择首个救回和首个丢失，完整身份如下；缺失表示尚无该类完整配对。案例不能估计机制占比。', '']
    for name, examples in cases.items():
        analysis.append(f'- {name}：{examples}')
    analysis.extend(['', '尚不能解释：具体碰撞、接触/准备、底层预测误差或候选排序对成败的因果份额。须按案例回到保存状态、候选及跨层请求审计，自动报告不编造归因。', '',
        '下一步按固定预算结束；仅在用户查询后作完整科学复核，不自动扩样、重训、恢复或建立下一实验。'])
    atomic_text(ROOT/'ANALYSIS_zh.md', '\n'.join(analysis)+'\n')
    print(f'{EXPERIMENT} report: {len(completed)}/450 complete; {status}')


if __name__ == '__main__':
    main()
