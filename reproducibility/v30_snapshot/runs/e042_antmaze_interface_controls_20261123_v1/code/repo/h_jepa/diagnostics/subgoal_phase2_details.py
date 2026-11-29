"""Descriptive physical and search diagnostics, separate from main endpoints."""
from collections import Counter
import json
import sys

import numpy as np
import torch

from subgoal_phase2_report import ROOT, collect, read, write, csv_write, statistic


def main():
    episodes, groups, rows=collect(ROOT/'results')
    assert len(episodes)==150, 'Only report complete baseline'
    windows=[]
    compute=[]
    for e in episodes:
        name=f"seed{e['seed']}/task_{e['task']:03d}_trace.pt"
        tr=torch.load(ROOT/'results'/name,weights_only=False)
        for level in (1,2,3):
            plans=[p for p in tr['plans'] if p['level']==level]
            item=dict(seed=e['seed'],task=e['task'],success=e['success'],level=level,
                      planning_calls=len(plans),episode_seconds=e['seconds'])
            if plans:
                item.update(optimization_iters_total=sum(sum(p['compute']['n_iters']) for p in plans),
                    optimization_iters_median=float(np.median([n for p in plans for n in p['compute']['n_iters']])),
                    recorded_solve_seconds=sum(p['compute']['wall_clock'] for p in plans),
                    candidate_iteration_products=sum(p['compute']['num_samples']*sum(p['compute']['n_iters']) for p in plans))
            compute.append(item)
        valid=[r for r in rows if r['seed']==e['seed'] and r['task']==e['task']
               and r['interface']=='L2->L1' and r['eligible']]
        for r in valid:
            t=r['step'];state=tr['states'][t:t+11];a=tr['actions'][t:t+10]
            q=state[:,3:7];norm=np.linalg.norm(q,axis=1)
            assert np.all(norm>0)
            q=q/norm[:,None]
            tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
            windows.append(dict(seed=e['seed'],task=e['task'],success=e['success'],step=t,
                predicted_start_ratio=r['predicted_start_ratio'],actual_start_ratio=r['actual_start_ratio'],
                no_actual_progress=r['actual_start_ratio']>=1,
                displacement_xy=r['displacement_xy'],
                path_length_xy=float(np.linalg.norm(np.diff(state[:,:2],axis=0),axis=1).sum()),
                action_outside_fraction=float((np.abs(a)>1).mean()),action_abs_max=float(np.abs(a).max()),
                height_min=float(state[:,2].min()),height_max=float(state[:,2].max()),
                tilt_max_degrees=float(tilt.max()),tilt_final_degrees=float(tilt[-1]),
                quaternion_norm_max_error=float(np.abs(norm-1).max())))
    episode_physics=[]
    for e in episodes:
        use=[w for w in windows if w['seed']==e['seed'] and w['task']==e['task']]
        for progress in ('all','progress','no_progress'):
            ws=[w for w in use if progress=='all' or w['no_actual_progress']==(progress=='no_progress')]
            item=dict(seed=e['seed'],task=e['task'],success=e['success'],group=progress,n=len(ws))
            if ws:
                for key in ('displacement_xy','path_length_xy','action_outside_fraction',
                            'height_min','tilt_max_degrees','actual_start_ratio','predicted_start_ratio'):
                    item[key+'_median']=float(np.median([w[key] for w in ws]))
            episode_physics.append(item)
    out={'compute':{},'physical':{},'exclusions':{}}
    for level in (1,2,3):
        cs=[x for x in compute if x['level']==level]
        out['compute'][f'L{level}']={key:statistic(cs,key) for key in
            ('planning_calls','optimization_iters_total','optimization_iters_median',
             'recorded_solve_seconds','candidate_iteration_products')}
    keys=('displacement_xy_median','path_length_xy_median','action_outside_fraction_median',
          'height_min_median','tilt_max_degrees_median')
    for group in ('all','progress','no_progress'):
        use=[x for x in episode_physics if x['group']==group]
        out['physical'][group]={key:statistic(use,key) for key in keys}
    for interface in ('L2->L1','L3->L2'):
        use=[r for r in rows if r['interface']==interface]
        out['exclusions'][interface]={'total_records':len(use),'eligible':sum(r['eligible'] for r in use),
            'source_counts':dict(Counter(r['source'] for r in use)),
            'generated_flag_counts_overlapping':{key:sum(r.get(key,False) for r in use if r['source']=='generated')
                for key in ('task_already_succeeded','crosses_termination','insufficient_budget')}}
    write(ROOT/'DESCRIPTIVE_DETAILS.json',out)
    csv_write(ROOT/'physical_windows.csv',windows)
    csv_write(ROOT/'episode_physical_metrics.csv',episode_physics)
    csv_write(ROOT/'episode_compute_metrics.csv',compute)
    lines=['# 辅助描述：物理运动、姿态与搜索量','',
        '本页为事后描述性辅助分析，不改变预注册主分析的样本纳入、阈值或区间。全部指标先在episode内汇总，再按任务ID归并。身体倾角由MuJoCo qpos的wxyz四元数计算，表示躯干局部z轴相对世界z轴的夹角；未预设异常姿态或停滞阈值。','',
        '## 全episode计算量（含成功后的原定预算）','',
        '|层|平均规划次数|平均优化迭代总数|平均记录求解秒数|候选×迭代总数均值|','|---|---:|---:|---:|---:|']
    for level,s in out['compute'].items():
        lines.append('|'+ '|'.join([level]+[f"{s[k]['mean']:.4g}" for k in
            ('planning_calls','optimization_iters_total','recorded_solve_seconds','candidate_iteration_products')])+'|')
    lines+=['','候选×迭代仅为记录量指标，不是FLOPs；各层horizon、模型成本不同，不能把它当作严格等计算预算。求解耗时含诊断记录开销及同机其他负载。','',
        '## 有效L2→L1的10步执行窗口','',
        '|窗口分组|净位移中位数的任务均值|路径长（同口径）|动作超界比例（同口径）|最低高度（同口径）|最大躯干倾角（度，同口径）|',
        '|---|---:|---:|---:|---:|---:|']
    for group,s in out['physical'].items():
        lines.append('|'+ '|'.join([group]+[f"{s[k]['mean']:.4g}" if s[k].get('n_tasks') else '无样本' for k in keys])+'|')
    lines+=['','progress/no_progress按主分析的实际latent残差比例<1或≥1分组；这不是物理可达性标签。位移、姿态、超界动作与latent误差之间的差异只作描述，不能当作单独的因果解释。','',
        '全部窗口保留在physical_windows.csv，任务汇总在episode_physical_metrics.csv，计算记录在episode_compute_metrics.csv。',
        '排除标记计数见DESCRIPTIVE_DETAILS.json；多个排除理由可能同时出现，不能直接相加。']
    (ROOT/'DESCRIPTIVE_DETAILS.md').write_text('\n'.join(lines)+'\n')
    print('DETAILS_COMPLETE',len(episodes),len(windows),len(compute),flush=True)


if __name__=='__main__':
    main()
