"""Task-clustered stage-two summaries, repeat comparisons, and static figures."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage2_20261023')
INTERFACES = ('L2->L1', 'L3->L2')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def csv_write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def eligible(row):
    return (row['source']=='generated' and row.get('horizon')==2
            and row.get('projected_frames')==2
            and not any(row.get(k,True) for k in
                ('task_already_succeeded','crosses_termination','insufficient_budget')))


def collect(folder):
    episodes, groups, rows = [], [], []
    for path in sorted(folder.glob('seed*/task_[0-9][0-9][0-9].json')):
        episode = read(path)
        stem = path.stem
        mp = path.with_name(stem+'_measure.json')
        vp = path.with_name(stem+'_validation.json')
        if not mp.exists() or not vp.exists():
            continue
        assert read(vp)['passed']
        episode = {k:episode[k] for k in ('seed','task','gpu','success','seconds','action_outside_fraction','action_abs_max')}
        episodes.append(episode)
        for row in read(mp)['rows']:
            rows.append({**episode, **{k:v for k,v in row.items() if k!='compute'}, 'eligible':eligible(row)})
        for interface in INTERFACES:
            valid = [r for r in read(mp)['rows'] if r['interface']==interface and eligible(r)]
            group = {**episode,'interface':interface,'n':len(valid)}
            if valid:
                for key in ('start_mse','predicted_mse','actual_mse','model_reality_mse',
                            'predicted_start_ratio','actual_start_ratio','displacement_xy'):
                    vals = [r[key] for r in valid if key in r]
                    if vals:
                        group[key+'_median'] = float(np.median(vals))
                        group[key+'_p90'] = float(np.quantile(vals,.9))
                group['predicted_no_progress_fraction'] = float(np.mean([r['predicted_start_ratio']>=1 for r in valid]))
                if interface=='L2->L1':
                    group['actual_no_progress_fraction'] = float(np.mean([r['actual_start_ratio']>=1 for r in valid]))
                    group['predicted_progress_actual_no_progress_fraction'] = float(np.mean([
                        r['predicted_start_ratio']<1 and r['actual_start_ratio']>=1 for r in valid]))
                    group['actual_minus_predicted_ratio_median'] = float(np.median([
                        r['actual_start_ratio']-r['predicted_start_ratio'] for r in valid]))
            groups.append(group)
    return episodes, groups, rows


def statistic(records,key):
    selected = [r for r in records if key in r]
    if not selected:
        return {'n_episodes':0,'n_tasks':0}
    # Average the three fixed checkpoints within a task before resampling tasks.
    taskids = sorted({r['task'] for r in selected})
    taskvalues = np.array([np.mean([r[key] for r in selected if r['task']==t]) for t in taskids])
    values = np.array([r[key] for r in selected], dtype=float)
    rng = np.random.default_rng(20261023)
    means = taskvalues[rng.integers(0,len(taskvalues),size=(10000,len(taskvalues)))].mean(axis=1)
    return dict(n_episodes=len(selected), n_tasks=len(taskids), mean=float(taskvalues.mean()),
                ci95=np.quantile(means,[.025,.975]).tolist(), episode_median=float(np.median(values)),
                episode_p10_p90=np.quantile(values,[.1,.9]).tolist(), episode_range=[float(values.min()),float(values.max())])


def stats(episodes,groups):
    result = {}
    for seed in ('all',42,43,44):
        eps = [r for r in episodes if seed=='all' or r['seed']==seed]
        gs = [r for r in groups if seed=='all' or r['seed']==seed]
        result[str(seed)] = {'success':statistic(eps,'success'),
            'action_outside_fraction':statistic(eps,'action_outside_fraction')}
        for interface in INTERFACES:
            use = [r for r in gs if r['interface']==interface]
            keys = [k for k in use[0] if k.endswith(('_median','_fraction'))] if use else []
            keys = sorted(set(k for r in use for k in r if k.endswith(('_median','_fraction'))))
            result[str(seed)][interface] = {k:statistic(use,k) for k in keys}
            result[str(seed)][interface]['by_outcome'] = {
                name:{k:statistic([r for r in use if r['success']==success],k) for k in keys}
                for name,success in [('success',True),('failure',False)]}
    return result


def fmt(s, percent=False):
    if not s.get('n_tasks'):
        return '无有效样本'
    scale = 100 if percent else 1
    unit = '%' if percent else ''
    return f"{s['mean']*scale:.3g}{unit} [{s['ci95'][0]*scale:.3g}, {s['ci95'][1]*scale:.3g}]"


def plots(groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2,2,figsize=(11,8))
    axes = axs.ravel()
    colors = {42:'#2078b4',43:'#e48225',44:'#3b9a60'}
    for seed in (42,43,44):
        g = [r for r in groups if r['seed']==seed and r['interface']=='L2->L1' and r['n']]
        for ax,key in zip(axes[:2],('predicted_start_ratio_median','actual_start_ratio_median')):
            a = np.sort([r[key] for r in g])
            if len(a):
                ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=f'seed{seed}',color=colors[seed])
        high = np.sort([r['predicted_start_ratio_median'] for r in groups
                        if r['seed']==seed and r['interface']=='L3->L2' and r['n']])
        if len(high):
            axes[2].step(high,np.arange(1,len(high)+1)/len(high),where='post',label=f'seed{seed}',color=colors[seed])
        axes[3].scatter([r['predicted_start_ratio_median'] for r in g],
                        [r['actual_start_ratio_median'] for r in g],s=20,alpha=.7,color=colors[seed],label=f'seed{seed}')
    for ax,title in zip(axes[:3],('L2 to L1: predicted residual','L2 to L1: actual residual','L3 to L2: predicted residual')):
        ax.set(title=title,xlabel='Episode median endpoint / start MSE',ylabel='Fraction of episodes')
        ax.axvline(1,color='gray',ls='--',lw=1)
        ax.set_xscale('log'); ax.grid(alpha=.2); ax.legend()
    axes[3].set(xlabel='Predicted residual (episode median)',ylabel='Actual residual (episode median)',title='L2 to L1: prediction versus execution')
    axes[3].set_xscale('log');axes[3].set_yscale('log')
    axes[3].axhline(1,color='gray',ls='--');axes[3].grid(alpha=.2)
    residuals=[r[k] for r in groups for k in ('predicted_start_ratio_median','actual_start_ratio_median') if k in r and r[k]>0]
    if residuals:
        limits=(min(residuals)*.8,max(1,max(residuals))*1.2)
        for ax in axes:ax.set_xlim(limits)
        axes[3].set_ylim(limits)
        axes[3].plot(limits,limits,':',color='gray',lw=1,label='equal residual')
        axes[3].legend()
    n=len({(r['seed'],r['task']) for r in groups})
    fig.suptitle(f'Controlled baseline: {n}/150 episodes; each point is one episode median')
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(ROOT/'stage2_distributions.png',dpi=180);plt.close(fig)


def final_audit(episodes):
    import torch
    from subgoal_validate import equal
    checks=[]
    numerical_audits=[]
    jobs={(j['seed'],j['task']):j['gpu'] for j in read(ROOT/'jobs.json')}
    for e in episodes:
        p=ROOT/'results'/f"seed{e['seed']}"/f"task_{e['task']:03d}"
        trace=torch.load(str(p)+'_trace.pt',weights_only=False)
        bank=torch.load(ROOT/'bank'/f"task_{e['task']:03d}.pt",weights_only=False)
        meta=read(Path(str(p)+'_environment.json'))
        validation=read(Path(str(p)+'_validation.json'))
        numerical_audits.extend(dict(seed=e['seed'],task=e['task'],**item)
                                for item in validation.get('batch_roundoff_audits',[]))
        normalizer=torch.load(ROOT.parent/f"ckpts/ant/ant_hjepa_l3/seed{e['seed']}/normalizer.pt",weights_only=False)['stats']['action']
        prefix_differences=[]
        for entry in trace['plans']:
            if entry['level']!=1:continue
            actions=entry['output']['actions'].numpy().reshape(-1,8).copy()
            actions*=normalizer['std'];actions+=normalizer['mean']
            step=entry['env_step'];n=min(10,len(actions),350-step)
            prefix_differences.append(float(np.abs(actions[:n]-trace['actions'][step:step+n,0]).max()))
        flags=dict(gpu_assignment=int(e['gpu'])==jobs[(e['seed'],e['task'])],
            cuda_binding={0:'26670bdd-1970-4729-9e05-a83975a383a1',3:'f87651a1-7bda-f5b5-98bd-4edc90c02cdb'}[int(e['gpu'])] in meta['cuda_properties'],
            selected_action_prefix_matches=bool(prefix_differences and max(prefix_differences)<1e-6),
            initial_environment=equal(trace['snapshots'][0]['environment'],bank['environment']),
            initial_integration=equal(trace['integration'][0],bank['environment']['integration']),
            initial_pixels=equal(trace['pixels'][0],bank['environment']['infos']['pixels']),
            task_goal_constant=all(np.array_equal(info['goal'],bank['environment']['infos']['goal'])
                and np.array_equal(info['goal_xy'],bank['environment']['infos']['goal_xy']) for info in trace['inputs']),
            initial_rng=equal(trace['snapshots'][0]['rng'],trace['rng_initial']),
            actions350=len(trace['actions'])==350,states351=len(trace['states'])==351,
            finite=bool(np.isfinite(trace['states']).all() and np.isfinite(trace['actions']).all()),
            finite_plans=all(torch.isfinite(x['output']['predictions']['predicted_embed_0']).all().item()
                             and torch.isfinite(x['final_costs']).all().item() for x in trace['plans']),
            egl_binding=meta['egl_device_path']['actual_egl_display_device_indices']==[int(e['gpu'])],
            default_msaa=meta['offSamples']==4,
            snapshot_steps={x['step'] for x in trace['snapshots']}=={x['env_step'] for x in trace['plans']})
        assert all(flags.values()),(e,flags)
        checks.append(dict(seed=e['seed'],task=e['task'],**flags))
    manifest=read(ROOT/'manifest.json')['files']
    changed=[]
    for name,expected in manifest.items():
        with open(name,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:changed.append(name)
    assert not changed,changed
    gates=[]
    for seed in (42,43,44):
        for gpu in (0,3):
            gate=read(ROOT/f'gate_seed{seed}_gpu{gpu}.json')
            assert all(gate['checks'].values()),gate
            gates.append(gate)
    write(ROOT/'FINAL_VALIDATION.json',dict(episodes=len(checks),checks=checks,
        protected_files=len(manifest),changed=changed,gates=gates,
        batch_roundoff_audits=numerical_audits,passed=True))


def cases(rows):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=[]
    # Descriptive extremes, at most one state per seed/outcome episode.
    for seed in (42,43,44):
        for success in (False,True):
            pool=[r for r in rows if r['seed']==seed and r['success']==success
                  and r['interface']=='L2->L1' and r['eligible'] and r['predicted_start_ratio']<1]
            if pool:
                selected.append(max(pool,key=lambda r:r['actual_start_ratio']))
    lines=['# 第二阶段案例：描述性极端样本','',
        '每个checkpoint分别从最终成功和失败轨迹中，选择预测有进展但实际残差比例最大的一个有效L2→L1状态。选择用于检查机制，不代表总体频率；高层latent目标没有对应的真实目标图像，图中只显示真实起点和10步终点。','']
    (ROOT/'cases').mkdir(exist_ok=True)
    details=[]
    for r in selected:
        stem=f"seed{r['seed']}_task{r['task']:03d}_step{r['step']:03d}"
        tr=torch.load(ROOT/'results'/f"seed{r['seed']}"/f"task_{r['task']:03d}_trace.pt",weights_only=False)
        t=r['step'];end=t+10
        actions=tr['actions'][t:end]
        state=tr['states'][t:end+1]
        item={k:v for k,v in r.items() if k not in ('gpu','seconds')}
        item.update(action_outside_fraction_window=float((np.abs(actions)>1).mean()),
                    height_min_window=float(state[:,2].min()),height_max_window=float(state[:,2].max()),
                    path_length_xy=float(np.linalg.norm(np.diff(state[:,:2],axis=0),axis=1).sum()),
                    quaternion_final=state[-1,3:7].tolist())
        details.append(item)
        fig,axes=plt.subplots(1,3,figsize=(10,3))
        for ax,idx,label in zip(axes[:2],(t,end),('Start','After 10 environment steps')):
            ax.imshow(tr['pixels'][idx].reshape(64,64,3));ax.set_title(label);ax.axis('off')
        axes[2].plot(state[:,0],state[:,1],'-o',markersize=3)
        axes[2].scatter(state[0,0],state[0,1],marker='s',label='start')
        axes[2].set(xlabel='x',ylabel='y',title='Actual trajectory');axes[2].axis('equal');axes[2].grid(alpha=.2)
        fig.suptitle(f"seed{r['seed']} task{r['task']} step{t}: predicted {r['predicted_start_ratio']:.3g}, actual {r['actual_start_ratio']:.3g}")
        fig.tight_layout();fig.savefig(ROOT/'cases'/f'{stem}.png',dpi=160);plt.close(fig)
        lines += [f"## {stem}（任务最终{'成功' if r['success'] else '失败'}）",'',
            f"目标MSE：起点 {r['start_mse']:.6g} → 预测 {r['predicted_mse']:.6g} / 实际 {r['actual_mse']:.6g}；预测—现实MSE {r['model_reality_mse']:.6g}。",
            f"10步净位移 {r['displacement_xy']:.4g}；路径长 {item['path_length_xy']:.4g}；身体高度 {item['height_min_window']:.4g}–{item['height_max_window']:.4g}；动作分量超界 {100*item['action_outside_fraction_window']:.2f}%。",
            '这是固定期限内预测与执行的差距。仅据此不能区分模型误差、动作限幅、目标不可达或优化不足；轨迹与规划前快照已保存，供第三阶段配对检验。','',
            f'![实际执行](cases/{stem}.png)','']
    (ROOT/'CASES.md').write_text('\n'.join(lines))
    write(ROOT/'cases/details.json',details)


def repeat_audit(pairs):
    import torch
    from subgoal_validate import equal
    def first_difference(a,b):
        indices=np.flatnonzero(np.any(a!=b,axis=tuple(range(1,a.ndim))))
        return int(indices[0]) if len(indices) else None
    result=[]
    for pair in pairs:
        name=f"seed{pair['seed']}/task_{pair['task']:03d}_trace.pt"
        a=torch.load(ROOT/'results'/name,weights_only=False)
        b=torch.load(ROOT/'repeat1'/name,weights_only=False)
        meta=read((ROOT/'repeat1'/name).with_name(Path(name).name.replace('_trace.pt','_environment.json')))
        validation=read((ROOT/'repeat1'/name).with_name(Path(name).name.replace('_trace.pt','_validation.json')))
        flags=dict(same_gpu=a['gpu']==b['gpu'],
            same_initial_environment=equal(a['snapshots'][0]['environment'],b['snapshots'][0]['environment']),
            same_initial_rng=equal(a['rng_initial'],b['rng_initial']),
            same_initial_physics=equal(a['integration'][0],b['integration'][0]),
            same_initial_pixels=equal(a['pixels'][0],b['pixels'][0]),
            task_goal_constant=all(np.array_equal(info['goal'],a['inputs'][0]['goal'])
                and np.array_equal(info['goal_xy'],a['inputs'][0]['goal_xy']) for info in b['inputs']),
            finite=bool(np.isfinite(b['actions']).all() and np.isfinite(b['states']).all()),
            complete350=len(b['actions'])==350 and len(b['states'])==351,
            egl_binding=meta['egl_device_path']['actual_egl_display_device_indices']==[int(b['gpu'])],
            default_msaa=meta['offSamples']==4,
            prediction_cost_validation=validation['passed'])
        assert all(flags.values()),(pair,flags)
        result.append({**pair,**flags,
            'first_pixel_difference_state':first_difference(a['pixels'],b['pixels']),
            'first_action_difference_step':first_difference(a['actions'],b['actions']),
            'first_physical_difference_state':first_difference(a['states'],b['states']),
            'final_xy_distance':float(np.linalg.norm(a['states'][-1,:2]-b['states'][-1,:2])),
            'initial_candidate_hashes_equal':all(x['candidates_hash']==y['candidates_hash']
                for x,y in zip(a['plans'][:3],b['plans'][:3]))})
    write(ROOT/'REPEAT_VALIDATION.json',result)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');args=ap.parse_args()
    episodes,groups,rows=collect(ROOT/'results')
    repetitions,repeatgroups,_=collect(ROOT/'repeat1')
    counts=Counter((r['interface'],r['source'],r['eligible']) for r in rows)
    result=stats(episodes,groups)
    if args.final:
        assert len(episodes)==150
        assert len(repetitions)==30
        assert len({(e['seed'],e['task']) for e in episodes})==150
        final_audit(episodes)
        cases(rows)
    paired=[]
    for r in repetitions:
        original=next(e for e in episodes if (e['seed'],e['task'])==(r['seed'],r['task']))
        assert original['gpu']==r['gpu']
        pair=dict(seed=r['seed'],task=r['task'],gpu=r['gpu'],
                  original_success=original['success'],repeat_success=r['success'],
                  success_changed=original['success']!=r['success'])
        for interface in INTERFACES:
            a=next(g for g in groups if (g['seed'],g['task'],g['interface'])==(r['seed'],r['task'],interface))
            b=next(g for g in repeatgroups if (g['seed'],g['task'],g['interface'])==(r['seed'],r['task'],interface))
            for key in ('predicted_start_ratio_median','actual_start_ratio_median','actual_no_progress_fraction'):
                if key in a and key in b:
                    pair[interface+'_'+key+'_original']=a[key]
                    pair[interface+'_'+key+'_repeat']=b[key]
                    pair[interface+'_'+key+'_difference']=b[key]-a[key]
        paired.append(pair)
    if args.final:
        paired=repeat_audit(paired)
    write(ROOT/'SUMMARY.json',dict(complete_episodes=len(episodes),repeat_episodes=len(repetitions),
        statistics=result,counts=[dict(interface=k[0],source=k[1],eligible=k[2],n=v) for k,v in counts.items()],
        repeat_pairs=paired))
    csv_write(ROOT/'episode_metrics.csv',groups)
    csv_write(ROOT/'interface_measurements.csv',rows)
    csv_write(ROOT/'repeat_comparisons.csv',paired)
    lines=['# H-JEPA 第二阶段：受控诊断基线','',
        f'已完成并校验：{len(episodes)}/150 个正式 episode；额外重复 {len(repetitions)}/30。',
        ('全部运行与最终审计已完成。' if args.final else '运行中：以下仅为当前已完成子集的临时统计，不能作为完整50任务总体结论。'),
        'Visual AntMaze，seed42/43/44，共享50个完整起点与目标，原始规划参数、350步预算、默认MSAA=4。无训练、无搜索预算或子目标筛选干预。','',
        '本报告属于新建受控协议，不能与之前69.33%或58.67%的不同初态评测直接作方法优劣比较。', '',
        '## 任务表现','',
        '|模型种子|完成任务|成功数|成功率及95%区间|动作分量超界比例及95%区间|',
        '|---|---:|---:|---|---|']
    for seed in (42,43,44,'all'):
        es=[e for e in episodes if seed=='all' or e['seed']==seed]
        s=result[str(seed)]
        lines.append(f"|{seed}|{len(es)}|{sum(e['success'] for e in es)}|{fmt(s['success'],True)}|{fmt(s['action_outside_fraction'],True)}|")
    lines+=['','区间以任务ID为重采样单位（10,000次，seed20261023）；合并结果先在同一任务内平均三个固定checkpoint，再重采样50个任务。区间不代表训练种子总体的不确定性。','',
        '## 子目标预测与执行','',
        '残差比例=目标时刻MSE/起点MSE；越小表示越接近目标，≥1表示latent误差没有降低。它不是经过校准的物理可达/不可达阈值。下表先求每episode内中位数或比例，再对任务汇总；方括号为95%任务bootstrap区间。','',
        '|种子|接口|预测残差（episode中位数的均值）|实际残差（同口径）|预测无进展率|实际无进展率|',
        '|---|---|---|---|---|---|']
    for seed in (42,43,44,'all'):
        for interface in INTERFACES:
            s=result[str(seed)][interface]
            lines.append('|'+ '|'.join([str(seed),interface,
                fmt(s.get('predicted_start_ratio_median',{})),fmt(s.get('actual_start_ratio_median',{})),
                fmt(s.get('predicted_no_progress_fraction',{}),True),fmt(s.get('actual_no_progress_fraction',{}),True)])+'|')
    lines+=['','L2→L1按原子目标的10步期限对齐。L3→L2在原轨迹中只测预测匹配；其20步目标通常在第10步被替换，不据此声称实际实现或失败。','',
        '主分析仅包含生成目标、普通horizon=2、两帧投影、尚未成功、期限内未终止且剩余预算充足的记录。目标替换、接口跳过、提前结束和期限不足均保留标签。','',
        '|接口|目标来源|主分析纳入|记录数|','|---|---|---|---:|']
    for (interface,source,valid),n in sorted(counts.items()):
        lines.append(f'|{interface}|{source}|{valid}|{n}|')
    lines+=['','## 成功与失败轨迹','',
        '|接口|轨迹结果|有效episode数|预测残差均值 [95% CI]|实际残差均值 [95% CI]|预测—现实MSE均值 [95% CI]|',
        '|---|---|---:|---|---|---|']
    for interface in INTERFACES:
        for outcome in ('success','failure'):
            s=result['all'][interface]['by_outcome'][outcome]
            lines.append('|'+ '|'.join([interface,outcome,str(s.get('predicted_start_ratio_median',{}).get('n_episodes',0)),
                fmt(s.get('predicted_start_ratio_median',{})),fmt(s.get('actual_start_ratio_median',{})),
                fmt(s.get('model_reality_mse_median',{}))])+'|')
    lines+=['','这是按任务最终结果分组的描述性比较，不是失败原因的因果估计。','',
        '## 重复性与解释边界','',
        f'当前同卡同状态同随机流重复 {len(paired)} 对，其中任务成功/失败标签变化 {sum(p["success_changed"] for p in paired)} 对。重复运行独立于150次主基线，不扩大主分析样本量。逐任务两次观测见 repeat_comparisons.csv。',
        '默认渲染在阶段一已有微小像素波动并可被闭环放大；本阶段保持默认渲染，重复差异描述整条闭环的不稳定性，不把它全部归因于渲染。',
        '动作超出环境[-1,1]边界时仍保持原算法行为；MuJoCo控制限幅可能参与模型—现实偏差。本阶段只记录，不进行裁剪修复。',
        '本阶段能检验原方法是否稳定出现子目标预测/执行差距及其频率；尚不能把差距唯一归因于高层目标不可达、搜索不足或时间不匹配。固定目标、更多搜索和已知可达正对照的扩展仍属于第三阶段。','',
        '完整明细：interface_measurements.csv；任务级指标：episode_metrics.csv；汇总与区间：SUMMARY.json；协议：PROTOCOL.md；状态库：bank/；可恢复轨迹：results/。']
    if paired:
        lines+=['','重复子集的两次任务成功率（同一10任务/种子）：','',
                '|种子|完整重复对数|主运行成功率|重复成功率|标签变化数|','|---|---:|---:|---:|---:|']
        for seed in (42,43,44):
            ps=[p for p in paired if p['seed']==seed]
            if ps:
                lines.append(f"|{seed}|{len(ps)}|{100*np.mean([p['original_success'] for p in ps]):.1f}%|{100*np.mean([p['repeat_success'] for p in ps]):.1f}%|{sum(p['success_changed'] for p in ps)}|")
        lines+=['','|L2→L1指标|重复减主运行的中位差|差值范围|','|---|---:|---|']
        for key in ('predicted_start_ratio_median','actual_start_ratio_median','actual_no_progress_fraction'):
            k='L2->L1_'+key+'_difference'
            vs=[p[k] for p in paired if k in p]
            if vs:lines.append(f'|{key}|{np.median(vs):.4g}|{min(vs):.4g}–{max(vs):.4g}|')
    if args.final:
        audits=read(ROOT/'FINAL_VALIDATION.json')['batch_roundoff_audits']
        lines+=['','最终完整性审计通过；详见 FINAL_VALIDATION.json、REPEAT_VALIDATION.json。描述性案例见 [CASES.md](CASES.md)。',
            f'原1e-5预测代价核验触发额外检查的基线规划记录共{len(audits)}条，均通过同一选中动作在单条/原批量大小下直接重算的核验。原记录与模型预测保持不变；检查细节见 NUMERICAL_AMENDMENT.md 和对应_validation.json。',
            '第一阶段已有小规模固定目标与可达证据结果，但不将其混入本阶段50任务发生率或重复区间。']
    if groups:
        plots(groups)
        lines+=['','![诊断分布](stage2_distributions.png)']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('REPORT',len(episodes),len(repetitions),flush=True)


if __name__=='__main__':
    main()
