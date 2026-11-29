"""Task-clustered paired statistics and independent saved-output audits."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from subgoal_phase2_report import csv_write, write
from subgoal_phase3_prepare import ROOT


def read(path):return json.loads(path.read_text())


def eligible(row):
    return not row['crosses_termination'] and not row.get('evidence_crosses_termination',False)


def statistic(rows,key):
    # Average repeats within state, states within episode, checkpoints within
    # task; only task IDs enter the bootstrap sampling distribution.
    by_state=defaultdict(list)
    for r in rows:
        if key in r:by_state[(r['seed'],r['task'],r['step'])].append(float(r[key]))
    if not by_state:return dict(n_states=0,n_episodes=0,n_tasks=0)
    by_episode=defaultdict(list)
    for (seed,task,_),values in by_state.items():by_episode[(seed,task)].append(np.mean(values))
    by_task=defaultdict(list)
    for (_,task),values in by_episode.items():by_task[task].append(np.mean(values))
    values=np.array([np.mean(v) for _,v in sorted(by_task.items())])
    rng=np.random.default_rng(20261024)
    boot=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
    statevalues=np.array([np.mean(v) for v in by_state.values()])
    return dict(n_states=len(by_state),n_episodes=len(by_episode),n_tasks=len(by_task),
        mean=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
        state_median=float(np.median(statevalues)),state_p10_p90=np.quantile(statevalues,[.1,.9]).tolist(),
        state_range=[float(statevalues.min()),float(statevalues.max())])


def fmt(s):
    return f"{s['mean']:.4g} [{s['ci95'][0]:.4g}, {s['ci95'][1]:.4g}]" if s.get('n_tasks') else '无有效样本'


def audit_state(folder):
    complete=read(folder/'COMPLETE.json');selection=complete['selection'];assert complete['passed']
    payload=torch.load(ROOT/'states'/f"{selection['id']}.pt",weights_only=False)
    meta=read(folder/'environment.json')
    assert meta['offSamples']==4 and meta['egl_device_path']['actual_egl_display_device_indices']==[selection['gpu']]
    assert {0:'26670bdd',3:'f87651a1'}[selection['gpu']] in meta['cuda_properties']
    normalizer=torch.load(ROOT.parent/f"ckpts/ant/ant_hjepa_l3/seed{selection['seed']}/normalizer.pt",weights_only=False)['stats']['action']
    def motor_actions(plan):
        a=plan['output']['actions'].numpy().reshape(-1,8).copy()
        a*=normalizer['std'];a+=normalizer['mean']
        return a
    assert len(complete['rows'])==32 and len(complete['witnesses'])==2
    checks=0
    for row in complete['rows']:
        level=row['level'];branch=row['branch'];kind=row['kind'];rep=row['repeat']
        result=torch.load(folder/f'L{level+1}_{kind}_{branch}_rep{rep}.pt',weights_only=False)
        target=result['target'];m=result['metrics'];plans=result['plans']
        assert len(result['actions'])==(10 if level==1 else 20)
        if level==1:
            expected_actions=motor_actions(plans[0])
            if branch=='D':expected_actions=np.concatenate([expected_actions[:5],motor_actions(plans[1])])
        else:
            expected_actions=np.concatenate([motor_actions(p) for p in plans if p['level']==1])
        assert np.array_equal(expected_actions,result['actions']), 'Planned and executed actions differ'
        assert np.array_equal(result['integration'][0],payload['snapshot']['environment']['integration'])
        assert np.array_equal(result['initial_info']['pixels'],payload['snapshot']['environment']['infos']['pixels'])
        for execution in result['execution']:
            for info in execution['infos']:
                assert np.array_equal(info['goal'],payload['snapshot']['environment']['infos']['goal'])
                assert np.array_equal(info['goal_xy'],payload['snapshot']['environment']['infos']['goal_xy'])
        for key,embedding in [('actual_mse','actual'),('predicted_mse','prediction'),('start_mse','start')]:
            expected=float((result[embedding]-target).square().mean())
            assert abs(expected-row[key])<1e-7 and row[key]==m[key]
        assert abs(float((result['prediction']-result['actual']).square().mean())-m['model_reality_mse'])<1e-7
        assert torch.equal(plans[0]['input']['goal_embed_0'],target)
        if branch=='D':
            feedback=next(p for p in plans if p['level']==level and p['offset']>0)
            assert torch.equal(feedback['input']['goal_embed_0'],target)
            assert feedback['offset']+feedback['remaining_steps']==(10 if level==1 else 20)
            assert feedback['compute']['horizon']==1 and feedback['input']['dense_upper_goal_projection']
        if branch in ('B','C'):
            assert len(plans[0]['trials'])==2 and plans[0]['retained_original']
            trials=plans[0]['trials']
            assert trials[0]['compute']['n_iters']==trials[1]['compute']['n_iters']
            assert plans[0]['selection_mses'][plans[0]['selected_trial']]<=plans[0]['selection_mses'][0]
            if branch=='B':assert trials[1]['optimizer_continued']
        if kind=='generated':
            assert torch.equal(target,payload['entries'][level]['input']['goal_embed_0'])
            assert torch.equal(plans[0]['trials'][0]['output']['actions'],payload['entries'][level]['output']['actions'])
            assert torch.equal(plans[0]['trials'][0]['output']['predictions']['predicted_embed_0'],
                               payload['entries'][level]['output']['predictions']['predicted_embed_0'])
            if level==1 and branch=='A':
                assert np.array_equal(result['integration'],payload['baseline_execution']['integration'][:11])
        else:
            witness=torch.load(folder/f'L{level+1}_witness.pt',weights_only=False)
            assert torch.equal(target,witness['target'])
        for plan in plans:
            for trial in plan['trials']:
                assert torch.isfinite(trial['output']['actions']).all()
                assert torch.isfinite(trial['output']['predictions']['predicted_embed_0']).all()
        assert np.isfinite(result['actions']).all() and np.isfinite(result['states']).all()
        assert all(np.isfinite(v) for v in m.values())
        checks+=1
    for level in (1,2):
        witness=torch.load(folder/f'L{level+1}_witness.pt',weights_only=False)
        assert np.abs(witness['actions']).max()<=1
        assert len(witness['actions'])==(10 if level==1 else 20)
        assert len(witness['execution'])==3
        assert all(np.array_equal(e['integration'],witness['execution'][0]['integration']) for e in witness['execution'][1:])
        assert torch.equal(witness['target'],witness['embeddings'][0])
        assert abs(float((witness['interface_prediction']-witness['target']).square().mean())-
                   witness['metrics']['witness_interface_model_mse'])<1e-7
        for kind in ('generated','reachable'):
            for branch in 'ABC':
                a=torch.load(folder/f'L{level+1}_{kind}_{branch}_rep0.pt',weights_only=False)
                b=torch.load(folder/f'L{level+1}_{kind}_{branch}_rep1.pt',weights_only=False)
                assert np.array_equal(a['actions'],b['actions']), 'Open-loop repeat actions changed'
                assert np.array_equal(a['integration'],b['integration']), 'Open-loop repeat physics changed'
    return dict(id=selection['id'],branches=checks,passed=True,seconds=complete['seconds'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--final',action='store_true')
    args=ap.parse_args();selection=read(ROOT/'selection.json')
    results=[read(p) for p in sorted((ROOT/'results').glob('*/COMPLETE.json'))]
    assert all(x['passed'] for x in results)
    if args.pilot or args.final:
        expected=selection['pilot_ids'] if args.pilot else [s['id'] for s in selection['states']]
        assert set(expected)<={r['selection']['id'] for r in results}
        if args.final:
            assert len(results)==120 and {r['selection']['id'] for r in results}==set(expected)
        audits=[audit_state(ROOT/'results'/s) for s in expected]
        protected=read(ROOT/'protected_manifest.json')['files']
        for path,wanted in protected.items():
            with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,path
        if args.final:
            for path,wanted in selection['source_trace_hashes'].items():
                with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,path
        validation=dict(passed=True,states=len(audits),branches=sum(x['branches'] for x in audits),
            audits=audits,protected_files_unchanged=len(protected),
            baseline_source_traces_verified=len(selection['source_trace_hashes']) if args.final else 0,
            estimated_total_gpu_hours=sum(x['seconds'] for x in audits)/len(audits)*120/3600)
        write(ROOT/('PILOT_VALIDATION.json' if args.pilot else 'FINAL_VALIDATION.json'),validation)
    rows=[r for x in results for r in x['rows']]
    witnesses=[dict(id=x['selection']['id'],seed=x['selection']['seed'],task=x['selection']['task'],
                    step=x['selection']['step'],**w) for x in results for w in x['witnesses']]
    witness_lookup={(w['id'],w['level']):w for w in witnesses}
    for row in rows:
        row['evidence_crosses_termination']=row['kind']=='reachable' and witness_lookup[(row['id'],row['level'])]['crosses_termination']
    lookup={(r['id'],r['level'],r['kind'],r['branch'],r['repeat']):r for r in rows}
    pairs=[];repeats=[]
    metrics=('predicted_start_ratio','actual_start_ratio','predicted_mse','actual_mse',
             'model_reality_mse','candidate_iteration_products','solver_seconds')
    for r in rows:
        r['actual_no_progress']=r['actual_start_ratio']>=1
        if r['branch']!='A':
            a=lookup[(r['id'],r['level'],r['kind'],'A',r['repeat'])]
            pair={k:r[k] for k in ('id','seed','task','step','level','interface','kind','branch','repeat')}
            pair['eligible']=eligible(r) and eligible(a)
            pair.update({k+'_difference':r[k]-a[k] for k in metrics})
            pairs.append(pair)
        if r['repeat']==1:
            a=lookup[(r['id'],r['level'],r['kind'],r['branch'],0)]
            repeats.append({**{k:r[k] for k in ('id','seed','task','step','level','interface','kind','branch')},
                **{k+'_difference':r[k]-a[k] for k in metrics},
                'termination_changed':r['crosses_termination']!=a['crosses_termination']})
    summary={};paired_summary={};sensitivity={};repeat_summary={};positive={}
    for level in (1,2):
        for kind in ('generated','reachable'):
            for branch in 'ABCD':
                key=f'L{level+1}_{kind}_{branch}'
                use=[r for r in rows if (r['level'],r['kind'],r['branch'])==(level,kind,branch)]
                valid=[r for r in use if eligible(r)]
                summary[key]={k:statistic(valid,k) for k in (*metrics,'actual_no_progress','deadline_prediction_mse')}
                summary[key]['n_rows']=len(use);summary[key]['excluded_termination']=len(use)-len(valid)
                sensitivity[key]={k:statistic(use,k) for k in metrics[:4]}
                if branch!='A':
                    ps=[r for r in pairs if (r['level'],r['kind'],r['branch'])==(level,kind,branch)]
                    paired_summary[key]={k+'_difference':statistic([r for r in ps if r['eligible']],k+'_difference') for k in metrics}
                    paired_summary[key]['all_pairs_actual_difference']=statistic(ps,'actual_start_ratio_difference')
                rs=[r for r in repeats if (r['level'],r['kind'],r['branch'])==(level,kind,branch)]
                values=[r['actual_start_ratio_difference'] for r in rs]
                repeat_summary[key]=dict(n=len(values),actual_ratio_difference_range=[min(values),max(values)] if values else [],
                    median_absolute_difference=float(np.median(np.abs(values))) if values else None)
        ws=[w for w in witnesses if w['level']==level]
        for w in ws:
            w['witness_interface_start_ratio']=w['witness_interface_model_mse']/max(w['start_mse'],1e-12)
            w['replay_target_mse_max']=max(w['replay_target_mse'])
            a=lookup[(w['id'],level,'reachable','A',0)]
            w['solver_minus_witness_predicted_mse']=a['predicted_mse']-w['witness_interface_model_mse']
        positive[str(level)]={k:statistic([w for w in ws if not w['crosses_termination']],k) for k in
            ('witness_interface_model_mse','witness_model_mse','witness_interface_start_ratio','replay_target_mse_max','solver_minus_witness_predicted_mse')}
        positive[str(level)]['macro_outside_domain']=sum(not w['witness_macro_in_solver_bounds'] for w in ws)
        positive[str(level)]['within_domain_solver_minus_witness_predicted_mse']=statistic(
            [w for w in ws if not w['crosses_termination'] and w['witness_macro_in_solver_bounds']],
            'solver_minus_witness_predicted_mse')
    csv_write(ROOT/'branch_metrics.csv',rows);csv_write(ROOT/'paired_differences.csv',pairs)
    csv_write(ROOT/'repeat_differences.csv',repeats);csv_write(ROOT/'witness_metrics.csv',witnesses)
    write(ROOT/'SUMMARY.json',dict(states=len(results),branches=len(rows),summary=summary,
        paired=paired_summary,all_rows_sensitivity=sensitivity,repeat=repeat_summary,positive_controls=positive))
    lines=['# 第三阶段：固定目标配对实验','',f'当前完成 {len(results)}/120 状态，{len(rows)}/3840 分支。',
        '全部完成并通过最终审计。' if args.final else '这是当前已完成子集的临时统计，未完成全量时不作总体结论。','',
        '每状态两个接口、生成/已知可达两类目标、A/B/C/D四分支、两次执行。无训练。分支与抽样定义见[PROTOCOL.md](PROTOCOL.md)。',
        '残差比例是期限终点目标MSE/起点目标MSE；不是物理可达性标签。以下先平均重复与同episode的状态，再按任务ID汇总；区间为任务bootstrap。机制分层样本不估计总体发生率。','',
        '|接口/目标/分支|有效状态|预测残差 [95% CI]|实际残差 [95% CI]|实际目标MSE [95% CI]|实际无进展比例 [95% CI]|终止排除行|',
        '|---|---:|---|---|---|---|---:|']
    for key,s in summary.items():
        lines.append(f"|{key}|{s['actual_start_ratio']['n_states']}|{fmt(s['predicted_start_ratio'])}|{fmt(s['actual_start_ratio'])}|{fmt(s['actual_mse'])}|{fmt(s['actual_no_progress'])}|{s['excluded_termination']}|")
    lines+=['','B/C保留A原方案。B继续相同优化器，C增加独立初始化；接口求解迭代均恰为A的2倍，L3接口后续L1分解维持原预算。D初始预测与A相同，反馈后的最新预测另存deadline_prediction_mse，期限没有重置。','',
        '## 与A配对的变化（负值表示误差降低）','',
        '|接口/目标/分支|配对状态|预测残差差值 [95% CI]|实际残差差值 [95% CI]|实际目标MSE差值 [95% CI]|',
        '|---|---:|---|---|---|']
    for key,s in paired_summary.items():
        lines.append(f"|{key}|{s['actual_start_ratio_difference']['n_states']}|{fmt(s['predicted_start_ratio_difference'])}|{fmt(s['actual_start_ratio_difference'])}|{fmt(s['actual_mse_difference'])}|")
    lines+=['','常规配对仅纳入两边均未发生任务终止的重复；可达目标若证据动作跨越任务终止，也从常规分析排除。全部原始行和全量敏感性统计仍保留在SUMMARY.json中。','',
        '## 已知可达证据','',
        '|接口|证据动作同接口预测MSE [95% CI]|物理重放latent误差最大值 [95% CI]|A预测MSE减证据预测MSE [95% CI]|宏动作超出求解域状态数|',
        '|---|---|---|---|---:|']
    for level,s in positive.items():
        lines.append(f"|L{int(level)+1}->L{level}|{fmt(s['witness_interface_model_mse'])}|{fmt(s['replay_target_mse_max'])}|{fmt(s['solver_minus_witness_predicted_mse'])}|{s['macro_outside_domain']}|")
    lines+=['','证据目标由实际合法动作产生，物理重放核验通过；L3的同接口预测使用该动作编码出的L2宏动作。宏动作超出求解域时，不能把求解器与证据的代价差单归因于优化不足。','',
        '两类目标虽从相同状态出发，其latent距离、位移难度可能不同，均值差不作为高层目标生成的因果证据。','',
        '## 重复波动','',
        '|接口/目标/分支|重复对数|实际残差差值范围（重复1−0）|绝对差中位数|','|---|---:|---|---:|']
    for key,s in repeat_summary.items():
        lines.append(f"|{key}|{s['n']}|{s['actual_ratio_difference_range']}|{s['median_absolute_difference']}|")
    lines+=['','逐分支数据：branch_metrics.csv；配对差：paired_differences.csv；重复差：repeat_differences.csv；可达证据：witness_metrics.csv。状态和原始分支轨迹保存在states/及results/。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('REPORT',len(results),len(rows),flush=True)


if __name__=='__main__':main()
