"""CPU-only task-cluster summaries of E046 local branch experiments."""
from io_utils import *
import csv
import math
import random
import statistics

BRANCHES = ('H2T', 'H2F', 'H2R')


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
    rng = random.Random(read(ROOT/'CONFIG_FROZEN.json')['bootstrap_seed'])
    boots = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    alpha = 1 - level
    return dict(mean=statistics.mean(values), ci=[percentile(boots, alpha / 2), percentile(boots, 1 - alpha / 2)],
                clusters=len(values), level=level, degenerate=len(set(values)) == 1,
                inferential_valid=len(values) >= 2 and len(set(values)) > 1,
                caution='Descriptive local endpoint; degenerate bootstrap does not prove equivalence.' if len(set(values)) == 1 else None)


def publish():
    jobs=read(ROOT/'JOBS.json'); keys=read(ROOT/'FORMAL_JOBS.json')
    receipts={}; missing=[]; evidence={}; rows=[]
    for key in keys:
        path=ROOT/'done'/f'{key}.json'
        if not path.exists():
            missing.append(dict(key=key,error=read(ROOT/'errors'/f'{key}.json').get('error') if (ROOT/'errors'/f'{key}.json').exists() else None))
            continue
        row=read(path)
        assert row['complete'] and not row['error'] and row['job']==jobs[key]
        assert row==read(Path(row['attempt'])/'result.json')
        assert set(row['branches'])==set(BRANCHES)
        assert row['checks']['h2_shared_prefix']
        assert len({b['progress10'] for b in row['branches'].values()})==1
        assert all(numeric(b['progress20']) for b in row['branches'].values())
        receipts[key]=row;evidence[str(path)]=sha(path)
        for branch,b in row['branches'].items():
            rows.append(dict(job=key,source_key=row['source_key'],seed=row['seed'],task=row['task'],
                source_step=row['source_step'],branch=branch,progress10=b['progress10'],progress20=b['progress20'],
                diagnostic_success=b['diagnostic_success'],physical_steps=b['physical_steps']))
    all_tasks={task:[k for k in keys if jobs[k]['source_key'].split('_')[1]==f't{task}'] for task in range(50)}
    full_tasks={task for task,group in all_tasks.items() if len(group)==6 and all(k in receipts for k in group)}
    comparisons={}
    for a,b,primary in [('H2T','H2F',True),('H2F','H2R',False),('H2T','H2R',False)]:
        task_values={};checkpoint={};values={};positive=negative=zero=0
        for key,row in receipts.items():
            if row['task'] not in full_tasks:continue
            delta=row['branches'][a]['progress20']-row['branches'][b]['progress20']
            task_values.setdefault(row['task'],[]).append((row['seed'],delta))
            checkpoint.setdefault(str(row['seed']),[]).append(delta)
            values[row['source_key']]=delta
            positive+=int(delta>0);negative+=int(delta<0);zero+=int(delta==0)
        comparisons[a+'-'+b]=dict(**interval({task:task_mean(v) for task,v in task_values.items()},.95),
            primary=primary,paired_sources=len(values),by_checkpoint={s:dict(mean=statistics.mean(v),n=len(v)) for s,v in checkpoint.items()},
            positive=positive,negative=negative,zero=zero,source_values=values,
            interpretation='fixed original L3 target, remaining deadline matched; local request preservation contrast' if primary else
                'descriptive; F-R changes planning horizon/projection/initialization as well as goal' if a=='H2F' else 'descriptive historical continuation replication')
    by_checkpoint={}
    for seed in (42,43,44):
        by_checkpoint[str(seed)]={branch:dict(completed=len(v:=[row for row in rows if row['seed']==seed and row['branch']==branch]),
            mean_progress20=statistics.mean(row['progress20'] for row in v) if v else None,
            local_success_absorptions=sum(row['diagnostic_success'] for row in v)) for branch in BRANCHES}
    sources=read(ROOT/'SOURCES.json')
    by_position={position:{branch:dict(completed=len(v:=[row for row in rows if sources[row['source_key']]['position']==position and row['branch']==branch]),
        mean_progress20=statistics.mean(row['progress20'] for row in v) if v else None) for branch in BRANCHES} for position in ('early','late')}
    used=sum(read(p)['interaction_steps'] for p in (ROOT/'attempts').glob('*/*/result.json'))
    result=dict(updated=now(),experiment='E059',complete=len(receipts)==len(keys),completed_sources=len(receipts),planned_sources=len(keys),
        full_task_clusters=len(full_tasks),branch_outcomes=len(rows),missing=missing,comparisons=comparisons,
        by_checkpoint=by_checkpoint,by_position=by_position,recorded_total_interaction_steps=used,evidence_sha256=evidence,
        statistical_scope='reused development tasks and fixed checkpoints; 20-step local endpoint; not full-task success, equivalence, or deployment-cost validation')
    write(ROOT/'RESULTS.json',result)
    with (ROOT/'RESULTS.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['job','source_key','seed','task','source_step','branch','progress10','progress20','diagnostic_success','physical_steps'])
        writer.writeheader();writer.writerows(rows)
    text=['# E059固定目标续策结果',f"\n保存时间：{result['updated']}；完成{len(receipts)}/300源、{len(rows)}/900分支、{len(full_tasks)}/50完整task簇。",
        '\n唯一主要检验T−F；F−R不是纯目标刷新效应。不显著不等于等效；复用开发面板不是独立确认。',
        '\n|比较|主要|均值差maze cell|95%任务簇区间|完整task|配对状态|','|---|---|---:|---|---:|---:|']
    for name,c in comparisons.items():text.append(f"|{name}|{c['primary']}|{c['mean']}|{c['ci']}|{c['clusters']}|{c['paired_sources']}|")
    text+=['\n## 各checkpoint',json.dumps(by_checkpoint,ensure_ascii=False,indent=2),
        '\n当前为自动结果汇总，科学复核待用户查询；不启动任何后续实验。']
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')
    write(ROOT/'DIAGNOSTICS.json',dict(updated=now(),features={k:r['features'] for k,r in receipts.items()},checks={k:r['checks'] for k,r in receipts.items()},
        missing=missing,scope='common original-g3 distances and request differences are diagnostics, not unique causal mediation'))
    return result


if __name__=='__main__':publish()


