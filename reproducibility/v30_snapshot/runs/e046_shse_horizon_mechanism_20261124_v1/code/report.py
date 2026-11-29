"""CPU-only task-cluster summaries of E046 local branch experiments."""
from io_utils import *
import csv
import math
import random
import statistics

BRANCHES = ('H1R', 'H2R', 'H2T', 'H2PLUS_R')


def source_map():
    values = read(ROOT / 'SOURCES.json')
    if isinstance(values, dict) and 'sources' in values:
        values = values['sources']
    if isinstance(values, list):
        values = {s.get('source_key', s.get('key')): s for s in values}
    return values


def numeric(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def progress_value(branch, span):
    value = branch.get(f'progress{span}')
    if numeric(value):
        return float(value)
    start, end = branch.get('distance_start'), branch.get(f'distance{span}')
    if numeric(start) and numeric(end):
        return float(start) - float(end)
    return None


def percentile(xs, p):
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def task_mean(values):
    """Equal weight checkpoints, then available states within a checkpoint."""
    seeds = {}
    for seed, value in values:
        seeds.setdefault(seed, []).append(value)
    return statistics.mean(statistics.mean(v) for v in seeds.values())


def interval(task_values, level):
    if not task_values:
        return dict(mean=None, ci=None, clusters=0, level=level, degenerate=False, inferential_valid=False)
    values = list(task_values.values())
    rng = random.Random(20261124)
    boots = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    alpha = 1 - level
    return dict(mean=statistics.mean(values), ci=[percentile(boots, alpha / 2), percentile(boots, 1 - alpha / 2)],
                clusters=len(values), level=level, degenerate=len(set(values)) == 1,
                inferential_valid=len(values) >= 2 and len(set(values)) > 1,
                caution='Descriptive local endpoint; degenerate bootstrap does not prove equivalence.' if len(set(values)) == 1 else None)


def publish():
    jobs = read(ROOT / 'JOBS.json')
    keys = read(ROOT / 'FORMAL_JOBS.json')
    sources = source_map()
    receipts, missing, failed = {}, [], []
    evidence = {}
    for k in keys:
        p = ROOT / 'done' / f'{k}.json'
        if p.exists():
            r = read(p)
            assert r['complete'] and not r.get('error'), ('invalid done receipt', k)
            assert r['job']['key'] == k and r['job']['phase'] == 'formal'
            assert r['job']['source_key'] == jobs[k]['source_key']
            expected_branches = {'H1R', 'H2R', 'H2T'} | ({'H2PLUS_R'} if jobs[k].get('plus') else set())
            assert set(r.get('branches', {})) == expected_branches, ('branch completeness', k)
            assert all(progress_value(b, span) is not None for b in r['branches'].values() for span in (10, 20)), ('missing endpoint', k)
            attempt = Path(r['attempt']) / 'result.json'
            assert read(attempt) == r, ('receipt/attempt mismatch', k)
            evidence[str(p)] = sha(p)
            evidence[str(attempt)] = sha(attempt)
            receipts[k] = r
        else:
            missing.append(k)
            if (ROOT / 'errors' / f'{k}.json').exists():
                failed.append(k)
    by_task_expected = {}
    for k in keys:
        s = sources[jobs[k]['source_key']]
        by_task_expected.setdefault(int(s['task']), []).append(k)
    full_tasks = {task for task, group in by_task_expected.items() if all(k in receipts for k in group)}
    rows, by_model = [], {}
    for k in keys:
        seed = int(sources[jobs[k]['source_key']]['seed'])
        model = by_model.setdefault(str(seed), dict(completed_sources=0, planned_sources=0, branches={}))
        model['planned_sources'] += 1
    for k, r in receipts.items():
        s = sources[jobs[k]['source_key']]
        seed, task = int(s['seed']), int(s['task'])
        by_model[str(seed)]['completed_sources'] += 1
        for branch_name, branch in r.get('branches', {}).items():
            assert branch_name in BRANCHES, branch_name
            row = dict(job=k, source_key=jobs[k]['source_key'], seed=seed, task=task,
                       source_step=s.get('step', s.get('physical_step')), position=s.get('position', s.get('slot')),
                       branch=branch_name, progress10=progress_value(branch, 10), progress20=progress_value(branch, 20),
                       diagnostic_success=bool(branch.get('diagnostic_success', branch.get('success_absorbed', False))),
                       physical_steps=branch.get('physical_steps'), interaction_steps=r['interaction_steps'])
            rows.append(row)
            bm = by_model[str(seed)]['branches'].setdefault(branch_name, dict(completed=0, diagnostic_success_absorptions=0, p10=[], p20=[]))
            bm['completed'] += 1
            bm['diagnostic_success_absorptions'] += int(row['diagnostic_success'])
            for span in (10, 20):
                if numeric(row[f'progress{span}']):
                    bm[f'p{span}'].append(row[f'progress{span}'])
    for model in by_model.values():
        for b in model['branches'].values():
            for span in (10, 20):
                values = b.pop(f'p{span}')
                b[f'mean_progress{span}'] = statistics.mean(values) if values else None

    comparisons = {}
    definitions = [('H1R-H2R@20', 'H1R', 'H2R', 20, .975),
                   ('H2T-H2R@20', 'H2T', 'H2R', 20, .975),
                   ('H1R-H2R@10_descriptive', 'H1R', 'H2R', 10, .95),
                   ('H2PLUS_R-H2R@20_descriptive', 'H2PLUS_R', 'H2R', 20, .95)]
    for label, a, b, span, level in definitions:
        per_task = {}
        by_seed = {}
        paired, positive, negative, zero = 0, 0, 0, 0
        source_values = {}
        for k, r in receipts.items():
            s = sources[jobs[k]['source_key']]
            seed, task = int(s['seed']), int(s['task'])
            if task not in full_tasks:
                continue
            branches = r.get('branches', {})
            if a not in branches or b not in branches:
                continue
            av, bv = progress_value(branches[a], span), progress_value(branches[b], span)
            if av is None or bv is None:
                continue
            difference = av - bv
            paired += 1
            positive += int(difference > 0)
            negative += int(difference < 0)
            zero += int(difference == 0)
            per_task.setdefault(task, []).append((seed, difference))
            by_seed.setdefault(str(seed), []).append(difference)
            source_values[jobs[k]['source_key']] = difference
        task_values = {t: task_mean(v) for t, v in per_task.items()}
        comparisons[label] = dict(**interval(task_values, level), paired_sources=paired,
                                 positive_source_differences=positive, negative_source_differences=negative,
                                 zero_source_differences=zero,
                                 by_checkpoint={s: dict(mean=statistics.mean(v), paired_sources=len(v)) for s, v in by_seed.items()},
                                 task_values=task_values, source_values=source_values)

    # Associations are descriptive, use no selected threshold or learned deployment rule.
    feature_pairs = {}
    target = comparisons['H1R-H2R@20']['source_values']
    for feature in ('S', 'G', 'target_distance', 'first_action_disagreement'):
        values = {}
        for k, r in receipts.items():
            source_key = jobs[k]['source_key']
            value = r.get('features', {}).get(feature)
            if source_key in target and numeric(value):
                s = sources[source_key]
                values.setdefault(int(s['task']), []).append((int(s['seed']), float(value), target[source_key]))
        task_pairs = [(task_mean([(s, x) for s, x, y in v]), task_mean([(s, y) for s, x, y in v])) for v in values.values()]
        corr = None
        if len(task_pairs) > 2:
            x, y = zip(*task_pairs)
            if statistics.pstdev(x) > 0 and statistics.pstdev(y) > 0:
                corr = statistics.correlation(x, y)
        feature_pairs[feature] = dict(tasks=len(task_pairs), descriptive_task_pearson=corr,
                                     inference='Association only; no OOF rule selection or deployment validation performed.')
    audit = read(ROOT / 'SOURCE_AUDIT.json') if (ROOT / 'SOURCE_AUDIT.json').exists() else None
    all_attempts = [read(p) for p in (ROOT / 'attempts').glob('*/*/result.json')]
    physical_steps = sum(int(r['interaction_steps']) for r in all_attempts)
    finished_jobs = {r['job']['key'] for r in all_attempts}
    unreported = []
    for p in (ROOT / 'progress').glob('*.json'):
        k = p.stem
        if k in jobs and k not in finished_jobs:
            progress = read(p)
            charged = int(progress.get('interaction_steps', 0))
            physical_steps += charged
            unreported.append(dict(job=k, recorded_steps=charged,
                                   possible_max_steps=int(jobs[k]['interaction_steps_cap']),
                                   caution='No final attempt receipt: actual activity after the final progress record is unknown.'))
    by_position = {}
    for position in ('early', 'late'):
        subset = [row for row in rows if row['position'] == position]
        summary = dict(completed_branches=len(subset), by_branch={}, comparisons={})
        for branch in BRANCHES:
            selected = [row for row in subset if row['branch'] == branch]
            if selected:
                summary['by_branch'][branch] = dict(completed=len(selected),
                    diagnostic_success_absorptions=sum(int(row['diagnostic_success']) for row in selected))
        for label, a, b, span, level in definitions:
            pairs = {}
            for row in subset:
                if row['task'] in full_tasks and row['branch'] in (a, b) and numeric(row[f'progress{span}']):
                    pairs.setdefault((row['task'], row['seed'], row['source_key']), {})[row['branch']] = row[f'progress{span}']
            task_groups = {}
            for (task, seed, source_key), values in pairs.items():
                if a in values and b in values:
                    task_groups.setdefault(task, []).append((seed, values[a] - values[b]))
            summary['comparisons'][label] = interval({t: task_mean(v) for t, v in task_groups.items()}, level)
        by_position[position] = summary
    complete = len(receipts) == len(keys) and not failed
    result = dict(updated=now(), experiment='E046', complete=complete, completed_sources=len(receipts),
                  planned_sources=len(keys), full_task_clusters=len(full_tasks),
                  planned_task_clusters=len(by_task_expected), missing=missing, failed=failed,
                  by_model=by_model, by_position=by_position, comparisons=comparisons, feature_associations=feature_pairs,
                  structural_source_audit=audit, interaction_steps=physical_steps,
                  interaction_steps_are_lower_bound=bool(unreported), unreported_attempts=unreported,
                  scientific_formal_interaction_steps=sum(int(r['interaction_steps']) for r in receipts.values()),
                  costs=[dict(job=k, interaction_steps=r['interaction_steps'], seconds=r.get('seconds'), compute=r.get('compute'))
                         for k, r in receipts.items()],
                  decision='COMPLETE_REQUIRES_SCIENTIFIC_REVIEW_NO_AUTOMATIC_NEXT_STAGE' if complete else 'INCOMPLETE_NO_PROMOTION_NO_AUTOMATIC_RETRY',
                  limitations=['Local 10/20 physical-step progress is not full 350-step task success.',
                               'Historical native-B state distribution; late states condition on survival and eligibility.',
                               '50 tasks at most; three checkpoints and multiple states are nested observations.',
                               'H2T versus H2R changes the whole continuation strategy; not a pure target-only intervention.',
                               'H2+ diagnostics cannot establish global optimality or pure model-error causality.',
                               'Concurrent worker time is not isolated deployment latency.',
                               'No automatic signal fitting, training, dataset expansion, or new experiment.'])
    write(ROOT / 'RESULTS.json', result)
    write(ROOT / 'RESULT_SOURCES.json', evidence)
    write(ROOT / 'DIAGNOSTICS.json', dict(updated=now(), feature_associations=feature_pairs,
                                        checks={k: r.get('checks', {}) for k, r in receipts.items()}, limitations=result['limitations']))
    fields = ['job', 'source_key', 'seed', 'task', 'source_step', 'position', 'branch', 'progress10', 'progress20',
              'diagnostic_success', 'physical_steps', 'interaction_steps']
    tmp = ROOT / 'RESULTS.csv.tmp'
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ROOT / 'RESULTS.csv')
    lines = ['# E046局部时域机制面板结果', '', f"更新时间：{result['updated']}。源状态完成 {len(receipts)}/{len(keys)}；完整任务簇 {len(full_tasks)}/{len(by_task_expected)}。",
             '', '指标为10/20物理步可通行路径进展；不代表350步完整回合成功率。', '',
             '|比较|均值差|区间|任务簇|配对状态|', '|---|---:|---|---:|---:|']
    for label, value in comparisons.items():
        lines.append(f"|{label}|{value['mean']}|{value['level']:.3f}: {value['ci']}|{value['clusters']}|{value['paired_sources']}|")
    lines += ['', '|checkpoint|完成源状态/计划|分支|完成分支|局部成功吸收次数|平均20步进展|', '|---|---|---|---:|---:|---:|']
    for seed, model in sorted(by_model.items()):
        for branch, value in model['branches'].items():
            lines.append(f"|{seed}|{model['completed_sources']}/{model['planned_sources']}|{branch}|{value['completed']}|{value['diagnostic_success_absorptions']}|{value['mean_progress20']}|")
    lines += ['', '|状态面板|比较|均值差|区间|任务簇|', '|---|---|---:|---|---:|']
    for position, summary in by_position.items():
        for label, value in summary['comparisons'].items():
            lines.append(f"|{position}|{label}|{value['mean']}|{value['ci']}|{value['clusters']}|")
    lines += ['', f"实际记录交互步：{physical_steps}（含工程/初始化）。缺失：{len(missing)}；故障：{len(failed)}。",
              '', f"无最终attempt回执的活动数：{len(unreported)}；非零时记录步数只是下界，最后progress之后实际活动unknown。",
              '', '两个预定20步机制比较各97.5%任务簇bootstrap区间；其余95%为描述性。整簇保留checkpoint/状态，先平均同模型状态，再平均模型。仅完整任务块用于比较。', '',
              '模型内信号的相关性不是执行前选择策略的验证。本面板完成后等待科学复核，不自动开展后续实验。退化bootstrap的inferential_valid=False，不据常量区间宣称等效或晋升。', '', '## 证据边界', '']
    lines += ['- ' + value for value in result['limitations']]
    (ROOT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    write(ROOT / 'RESEARCH_DECISION.json', dict(updated=now(), decision=result['decision'], complete=complete,
                                              scope='Development-state local mechanism panel; no full-task method promotion.'))
    (ROOT / 'RESEARCH_DECISION.md').write_text('# E046研究复核状态\n\n' + result['decision'] + '\n\n自动汇总只核对有限队列的完成与局部统计；机制归因、后续信息选择与完整任务实验需科学复核。无自动扩样、训练或下一阶段。\n')
    return result


if __name__ == '__main__':
    result = publish()
    print(json.dumps(clean(result), ensure_ascii=False, indent=2))
