"""CPU-only integrity checks, paired comparisons, and phase-one report."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage1_20261023')


def load(path):
    return json.loads(path.read_text())


def first_diff(a,b):
    axes=tuple(range(1,a.ndim))
    idx=np.flatnonzero(np.any(a!=b,axis=axes))
    return int(idx[0]) if len(idx) else None


def quant(x):
    a=np.asarray(x,dtype=float)
    return {'n':len(a),'median':float(np.median(a)),'p10':float(np.quantile(a,.1)),
            'p90':float(np.quantile(a,.9)),'min':float(a.min()),'max':float(a.max())} if len(a) else {'n':0}


def write_csv(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def main():
    summaries=[]; pairs=[]; measures=[]; integrity=[]; metadata=[]
    for task in (0,5,9):
        ref=None
        for gpu,rep in ((0,0),(0,1),(3,0),(3,1)):
            folder=ROOT/f'gpu{gpu}_rep{rep}'
            stem=f'task_{task:02d}'
            if not (folder/f'{stem}.json').exists(): continue
            summary=load(folder/f'{stem}.json'); summaries.append(summary)
            meta=load(folder/f'{stem}_environment.json'); metadata.append(meta)
            trace=torch.load(folder/f'{stem}_trace.pt',weights_only=False)
            bank=torch.load(ROOT/f'bank/{stem}.pt',weights_only=False)
            checks={'task':task,'gpu':gpu,'rep':rep,
                '350_actions':len(trace['actions'])==350,
                '351_states':len(trace['states'])==351,
                'initial_integration_exact':np.array_equal(trace['integration'][0],bank['environment']['integration']),
                'initial_pixels_exact':np.array_equal(trace['pixels'][0],bank['environment']['infos']['pixels']),
                'finite_actions':bool(np.isfinite(trace['actions']).all()),
                'finite_states':bool(np.isfinite(trace['states']).all()),
                'finite_plans':all(torch.isfinite(p['output']['predictions']['predicted_embed_0']).all().item() and
                                   torch.isfinite(p['final_costs']).all().item() for p in trace['plans']),
                'egl_binding':meta['egl_device_path']['actual_egl_display_device_indices']==[gpu],
                'msaa_default':meta['offSamples']==4,
                'restore_every_plan':{x['step'] for x in trace['snapshots']}=={x['env_step'] for x in trace['plans']}}
            integrity.append(checks)
            if ref is None: ref=trace
            else:
                aligned=[(a,b) for a,b in zip(ref['plans'],trace['plans'])
                         if (a['level'],a['env_step'])==(b['level'],b['env_step'])]
                pairs.append({'task':task,'reference':'gpu0_rep0','other':f'gpu{gpu}_rep{rep}',
                    'first_pixel_difference_state':first_diff(ref['pixels'],trace['pixels']),
                    'first_action_difference_index0':first_diff(ref['actions'],trace['actions']),
                    'first_physical_difference_state':first_diff(ref['integration'],trace['integration']),
                    'candidate_hash_mismatches':sum(a['candidates_hash']!=b['candidates_hash'] for a,b in aligned),
                    'aligned_solves':len(aligned),
                    'all_actions_exact':np.array_equal(ref['actions'],trace['actions']),
                    'all_physics_exact':np.array_equal(ref['integration'],trace['integration']),
                    'final_xy_difference':float(np.linalg.norm(ref['states'][-1,:2]-trace['states'][-1,:2]))})
            mp=folder/f'{stem}_measure.json'
            if mp.exists():
                for r in load(mp)['rows']:
                    measures.append({'task':task,'gpu':gpu,'rep':rep,**{k:v for k,v in r.items() if k!='compute'}})
    branches=[]; noise=[]
    for path in sorted((ROOT/'branches').glob('task_*_step_*.json')):
        if path.stem.endswith('_environment'):continue
        b=load(path)
        noise.append({'task':b['task'],'step':b['step'],**b['noise']})
        branches.extend({'task':b['task'],'step':b['step'],'gpu':b['gpu'],**r} for r in b['rows'])
    valid=[r for r in measures if r['source']=='generated' and not r['task_already_succeeded']
           and not r['crosses_termination'] and not r['insufficient_budget']]
    groups=[]
    for task in (0,5,9):
        for gpu,rep in ((0,0),(0,1),(3,0),(3,1)):
            for interface in ('L2->L1','L3->L2'):
                rows=[r for r in valid if (r['task'],r['gpu'],r['rep'],r['interface'])==(task,gpu,rep,interface)]
                if not rows:continue
                groups.append({'task':task,'gpu':gpu,'rep':rep,'interface':interface,
                    **{k:quant([r[k] for r in rows if k in r]) for k in
                       ('predicted_mse','actual_mse','model_reality_mse','start_mse','predicted_start_ratio','actual_start_ratio')},
                    'no_actual_progress_count':sum(r.get('actual_start_ratio',0)>=1 for r in rows),
                    'n':len(rows)})
    hashes=load(ROOT/'protected_manifest.json')
    changed=[p for p,h in hashes.items() if hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()!=h]
    result={'complete_episodes':len(summaries),'summaries':summaries,'pairs':pairs,
            'integrity':integrity,'protected_files_changed':changed,
            'group_stats':groups,'noise':noise,'branches':branches,
            'counts':{'all_interface_records':len(measures),'valid_generated_interface_records':len(valid),
                      'branch_states':len(noise),'branch_runs':sum('actual_mse' in r for r in branches)}}
    (ROOT/'SUMMARY.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    write_csv(ROOT/'interface_measurements.csv',measures)
    write_csv(ROOT/'branch_measurements.csv',branches)
    write_csv(ROOT/'repeat_comparisons.csv',pairs)
    lines=['# H-JEPA 第一阶段：受控子目标实现诊断','',
           f'当前落盘：{len(summaries)}/12 个350步完整运行；{len(noise)}/6 个配对分支状态。', '',
           'seed42；Visual AntMaze；预选任务0、5、9；GPU0/3各两遍；默认MSAA=4。此子集按既有诊断案例选择，不是总体发生率样本。', '',
           '## 流程与重复性','',
           f'- 原始源码/配置/权重/状态库保护检查：{len(hashes)}个文件，变化{len(changed)}个。',
           f'- 完整性检查：{sum(all(v for k,v in r.items() if k not in ("task","gpu","rep")) for r in integrity)}/{len(integrity)}次运行通过。',
           '- 日志开关结果见 logging_gate_gpu0.json、logging_gate_gpu3.json。', '',
           '|任务|GPU0 A|GPU0 B|GPU3 A|GPU3 B|','|---|---|---|---|---|']
    for task in (0,5,9):
        cells=[]
        for gpu,rep in ((0,0),(0,1),(3,0),(3,1)):
            s=next((s for s in summaries if (s['task'],str(s['gpu']),s['rep'])==(task,str(gpu),rep)),None)
            cells.append(('成功@'+str(int(s['metrics']['steps_to_success'][0]))) if s and s['metrics']['episode_successes'][0]
                         else ('未成功' if s else '待完成'))
        lines.append('|'+str(task)+'|'+'|'.join(cells)+'|')
    lines+=['','完整闭环不要求逐元素一致；下面记录输入、动作、物理分歧先后。初态必须一致。','',
            '|任务|相对GPU0 A|首图像差异状态步|首动作差异(0-based)|首物理差异状态步|候选哈希不同|',
            '|---|---|---|---|---|---|']
    for r in pairs:
        lines.append(f"|{r['task']}|{r['other']}|{r['first_pixel_difference_state']}|{r['first_action_difference_index0']}|{r['first_physical_difference_state']}|{r['candidate_hash_mismatches']}/{r['aligned_solves']}|")
    lines+=['','## 子目标误差','',
        'MSE为目标表示逐维均方误差。残差比例=终点目标MSE/起点目标MSE；1表示没有接近，0表示完全匹配。比例不是经过校准的成功阈值。仅纳入生成子目标、任务尚未成功、期间未终止、期限充足的记录。', '',
        '下表以每任务每次运行中位数为单位，展示四次运行的范围；不将同一轨迹中的规划当成独立任务。', '',
        '|任务|接口|有效记录数范围|预测残差比例中位数范围|实际残差比例中位数范围|预测—实际MSE中位数范围|',
        '|---|---|---|---|---|---|']
    for task in (0,5,9):
        for interface in ('L2->L1','L3->L2'):
            g=[r for r in groups if r['task']==task and r['interface']==interface]
            def span(key):
                vals=[r[key]['median'] for r in g if r[key]['n']]
                return f'{min(vals):.4g}–{max(vals):.4g}' if vals else '不作直接执行判断'
            if g:lines.append(f"|{task}|{interface}|{min(r['n'] for r in g)}–{max(r['n'] for r in g)}|{span('predicted_start_ratio')}|{span('actual_start_ratio')}|{span('model_reality_mse')}|")
    lines+=['','## 固定目标分支与可达证据','',
        '每任务预选第0、100步；同一状态所有分支均在同一卡完成，各执行两次。L2目标期限10步，L3目标期限20步。L3闭环在第10步按剩余10步重规划；单步L2终点使用dense投影到L3空间，此为固定期限诊断适配。', '',
        '已知可达目标由同状态合法证据动作产生，证据完整物理回放与模型预测分别检查。L3证据模型误差使用L1动作模型逐层投影，不能直接当成L2隐动作模型的误差。', '',
        '|任务/状态步|接口/目标|反馈|实际残差比例（两次）|实际MSE（两次）|预测MSE（两次）|','|---|---|---|---|---|---|']
    for task in (0,5,9):
        for step in (0,100):
            for level in (1,2):
                for kind,feedback in [('generated',False),('generated',True),('reachable',level==2)]:
                    rows=[r for r in branches if r.get('target_kind')==kind and r.get('level')==level
                          and r['task']==task and r['step']==step and r.get('feedback')==feedback]
                    if not rows:continue
                    fmt=lambda k:', '.join(f'{r[k]:.4g}' for r in rows)
                    lines.append(f"|{task}/{step}|L{level+1}→L{level} / {kind}|{feedback}|{fmt('actual_start_ratio')}|{fmt('actual_mse')}|{fmt('predicted_mse')}|")
    lines+=['','L3反馈分支的初始L2预测与最终执行经过不同反馈路径，二者差值不能单独视为同动作的模型误差；branch_measurements.csv另列按实际动作序列重新前向的L1模型误差。','',
            '|任务/状态步|接口|证据物理回放完全一致|证据目标重现MSE|证据动作模型MSE|证据位移(m)|','|---|---|---|---|---|---|']
    for r in branches:
        if r.get('target_kind')=='witness':
            lines.append(f"|{r['task']}/{r['step']}|L{r['level']+1}→L{r['level']}|{r['physical_replay_exact']}|{r['replay_target_mse']:.4g}|{r['witness_model_mse']:.4g}|{r['target_displacement_xy']:.3g}|")
    lines+=['','## 固定状态默认渲染噪声','', '|任务/状态步|L2最大MSE|L3最大MSE|像素最大差(0–255)|物理状态未变|','|---|---|---|---|---|']
    for r in noise:
        lines.append(f"|{r['task']}/{r['step']}|{r['L2']['max_mse']:.4g}|{r['L3']['max_mse']:.4g}|{r['max_pixel_delta']}|{r['physical_state_unchanged']}|")
    lines+=['','## 判断边界','',
            '- 能判断这些保存状态下，现有低层求解与执行能否接近实际生成的子目标，以及偏差是否超过重复渲染噪声。',
            '- 不能以非零latent残差证明物理不可达，也不能以三个预选任务估计总体发生率。',
            '- 已知可达目标和高层目标的难度不同；位移、起始latent距离在CSV中列出，平均差异不作因果解释。',
            '- 未训练模型、未增加候选数或迭代预算，未进行第二阶段150 episode或第三阶段120状态实验。',
            '- GPU共享其他负载，记录的耗时用于运行预算，不用于方法加速结论。',
            '- 与历史58.67%/69.33%不直接比较；使用受控完整状态库，属于独立诊断协议。','',
            '原始数据：gpu*_rep*/task_*_trace.pt；分支动作、目标、证据、完整状态：branches/*.pt；全部逐目标结果：interface_measurements.csv、branch_measurements.csv。']
    interpretation = ROOT/'INTERPRETATION.md'
    if interpretation.exists():
        lines[4:4] = [interpretation.read_text()]
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    assert not changed, changed
    assert all(all(v for k,v in row.items() if k not in ('task','gpu','rep')) for row in integrity)
    print(json.dumps({'episodes':len(summaries),'branch_states':len(noise),'branch_runs':result['counts']['branch_runs'],'protected_files_changed':changed}))


if __name__=='__main__':main()
