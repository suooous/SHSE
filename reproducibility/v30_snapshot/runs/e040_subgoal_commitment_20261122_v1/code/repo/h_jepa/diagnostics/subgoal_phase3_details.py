"""Posthoc strata, physical/compute summaries, plots and explanatory examples."""
import argparse
from collections import defaultdict
import json

import numpy as np
import torch

from subgoal_phase3_prepare import ROOT
from subgoal_phase3_report import statistic,fmt,read,eligible
from subgoal_phase2_report import write,csv_write


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true')
    ap.add_argument('--preview',action='store_true');args=ap.parse_args()
    complete=[read(p) for p in sorted((ROOT/'results').glob('*/COMPLETE.json'))]
    if args.final:assert len(complete)==120 and read(ROOT/'FINAL_VALIDATION.json')['passed']
    rows=[dict(r) for c in complete for r in c['rows']]
    if not rows:return
    selections={c['selection']['id']:c['selection'] for c in complete}
    witnesses={(c['selection']['id'],w['level']):w for c in complete for w in c['witnesses']}
    for r in rows:
        r['evidence_crosses_termination']=r['kind']=='reachable' and witnesses[(r['id'],r['level'])]['crosses_termination']
    lookup={(r['id'],r['level'],r['kind'],r['branch'],r['repeat']):r for r in rows}
    cuts={};strata=[];target_pairs=[];physics={};compute={};by_seed={};search_signs={};clipping={}
    for r in rows:
        r['clipped_minus_raw_reality_mse']=r['clipped_action_reality_mse']-r['l1_action_reality_mse']
        r['clipped_minus_raw_target_mse']=r['clipped_action_prediction_mse']-r['l1_action_prediction_mse']
    for level in (1,2):
        a=[r for r in rows if r['level']==level and r['branch']=='A' and r['repeat']==0]
        # Pooled target-distance cutoffs have the same meaning for both target
        # kinds. Diagnostic strata are posthoc, not newly declared endpoints.
        latent=np.quantile([r['start_mse'] for r in a],[1/3,2/3]).tolist()
        displacement=np.quantile([w['displacement_xy'] for (i,l),w in witnesses.items() if l==level],[1/3,2/3]).tolist()
        cuts[str(level)]=dict(pooled_start_mse_tertiles=latent,witness_displacement_tertiles=displacement)
        for r in [x for x in rows if x['level']==level]:
            r['latent_bin']=int(np.searchsorted(latent,r['start_mse'],side='right'))
            r['witness_displacement_bin']=int(np.searchsorted(displacement,witnesses[(r['id'],level)]['displacement_xy'],side='right'))
            r['stage']=selections[r['id']]['stage']
            r['baseline_success']=selections[r['id']]['success']
        for dimension in ('latent_bin','witness_displacement_bin','stage','baseline_success'):
            for group in sorted({r[dimension] for r in rows if r['level']==level}):
                for kind in ('generated','reachable'):
                    for branch in 'ABCD':
                        use=[r for r in rows if r['level']==level and r['kind']==kind and r['branch']==branch
                             and r[dimension]==group and eligible(r)]
                        strata.append(dict(level=level,dimension=dimension,group=group,kind=kind,branch=branch,
                            predicted=statistic(use,'predicted_start_ratio'),actual=statistic(use,'actual_start_ratio'),
                            actual_mse=statistic(use,'actual_mse'),start_mse=statistic(use,'start_mse')))
        for branch in 'ABCD':
            for r in [x for x in rows if x['level']==level and x['kind']=='generated' and x['branch']==branch]:
                other=lookup[(r['id'],level,'reachable',branch,r['repeat'])]
                if not eligible(r) or not eligible(other):continue
                target_pairs.append(dict(id=r['id'],seed=r['seed'],task=r['task'],step=r['step'],level=level,
                    branch=branch,repeat=r['repeat'],same_latent_bin=r['latent_bin']==other['latent_bin'],
                    generated_minus_reachable_actual_ratio=r['actual_start_ratio']-other['actual_start_ratio'],
                    generated_minus_reachable_actual_mse=r['actual_mse']-other['actual_mse'],
                    start_mse_generated=r['start_mse'],start_mse_reachable=other['start_mse']))
        for kind in ('generated','reachable'):
            for branch in 'ABCD':
                use=[r for r in rows if (r['level'],r['kind'],r['branch'])==(level,kind,branch)]
                key=f'L{level+1}_{kind}_{branch}'
                valid=[r for r in use if eligible(r)]
                clipping[key]={k:statistic(valid,k) for k in
                    ('l1_action_reality_mse','clipped_action_reality_mse','clipped_minus_raw_reality_mse',
                     'l1_action_prediction_mse','clipped_action_prediction_mse','clipped_minus_raw_target_mse')}
                for seed in (42,43,44):
                    selected=[r for r in use if r['seed']==seed and eligible(r)]
                    by_seed[f'{seed}_{key}']={k:statistic(selected,k) for k in
                        ('start_mse','predicted_mse','actual_mse','predicted_start_ratio','actual_start_ratio')}
                if branch!='A':
                    paired=[]
                    for r in use:
                        a=lookup[(r['id'],level,kind,'A',r['repeat'])]
                        if not eligible(r) or not eligible(a):continue
                        paired.append({**r,'predicted_difference':r['predicted_mse']-a['predicted_mse'],
                            'actual_difference':r['actual_mse']-a['actual_mse'],
                            'actual_ratio_difference':r['actual_start_ratio']-a['actual_start_ratio']})
                    for seed in (42,43,44):
                        selected=[r for r in paired if r['seed']==seed]
                        by_seed[f'{seed}_{key}'].update({k:statistic(selected,k) for k in
                            ('predicted_difference','actual_difference','actual_ratio_difference')})
                    state_pairs=defaultdict(list)
                    for r in paired:state_pairs[r['id']].append(r)
                    state_means=[(float(np.mean([r['predicted_difference'] for r in v])),
                                  float(np.mean([r['actual_difference'] for r in v]))) for v in state_pairs.values()]
                    search_signs[key]=dict(n_states=len(state_means),
                        prediction_improved=sum(p<-1e-7 for p,a in state_means),
                        actual_improved=sum(a<-1e-7 for p,a in state_means),
                        prediction_improved_actual_worsened=sum(p<-1e-7 and a>1e-7 for p,a in state_means),
                        tolerance_mse=1e-7,interpretation='Descriptive direction counts, not attainability or improvement significance.')
                compute[key]={k:statistic(use,k) for k in ('root_iterations','total_iterations','candidate_iteration_products','solver_seconds','wall_seconds')}
                physics[key]={k:statistic([r for r in use if eligible(r)],k) for k in
                    ('displacement_xy','path_length_xy','height_min','tilt_max_degrees','action_outside_fraction',
                     'l1_action_prediction_mse','l1_action_reality_mse','clipped_action_prediction_mse','clipped_action_reality_mse')}
    comparisons={}
    for level in (1,2):
        for branch in 'ABCD':
            for match in (False,True):
                use=[r for r in target_pairs if r['level']==level and r['branch']==branch and (not match or r['same_latent_bin'])]
                comparisons[f'L{level+1}_{branch}_'+('same_latent_bin' if match else 'all_shared_states')]={
                    k:statistic(use,k) for k in ('generated_minus_reachable_actual_ratio','generated_minus_reachable_actual_mse','start_mse_generated','start_mse_reachable')}
    write(ROOT/'STRATIFIED_DETAILS.json',dict(posthoc=True,cutoffs=cuts,strata=strata,shared_state_comparisons=comparisons,
        compute=compute,physical=physics,by_checkpoint=by_seed,paired_direction_counts=search_signs,
        offline_action_clipping=clipping))
    csv_write(ROOT/'target_type_pairs.csv',target_pairs)
    lines=['# 辅助分析：目标难度、物理运动和搜索量','',
        '本页为事后描述性分析。共享状态控制起点场景；按两类目标合并的起点latent MSE三分位作共同分箱，另按证据目标位移、原规划阶段和基线轨迹成败分层。高层生成latent没有真实目标坐标，不能假造其目标位移或声称已完全匹配目标难度。','',
        '同一个位移分组按该状态的证据目标位移标记两类目标，不表示高层生成目标具有相同位移需求。所有分层和样本量在STRATIFIED_DETAILS.json。','',
        '|配对条件|状态数|生成减可达实际残差 [95% CI]|生成减可达实际MSE [95% CI]|',
        '|---|---:|---|---|']
    for k,s in comparisons.items():
        lines.append(f"|{k}|{s['generated_minus_reachable_actual_ratio']['n_states']}|{fmt(s['generated_minus_reachable_actual_ratio'])}|{fmt(s['generated_minus_reachable_actual_mse'])}|")
    lines+=['','负值表示该口径下生成目标执行误差更小。共同latent分箱只是一项敏感性检查，不能消除目标姿态等未测难度。原始MSE与归一化残差都列出，避免分母差异被误读。','',
        '## 实际搜索量','',
        '|接口/目标/分支|接口迭代均值|全部迭代均值|候选×迭代|求解秒数|',
        '|---|---:|---:|---:|---:|']
    for k,s in compute.items():
        lines.append('|'+k+'|'+ '|'.join(f"{s[x]['mean']:.4g}" for x in ('root_iterations','total_iterations','candidate_iteration_products','solver_seconds'))+'|')
    lines+=['','候选×迭代不是FLOPs；反馈使用更短horizon，各层模型成本不同。共享GPU负载与诊断开销影响耗时。','',
        '## 运动与姿态','',
        '|接口/目标/分支|净位移|路径长|最低高度|最大倾角(度)|动作超界比例|',
        '|---|---:|---:|---:|---:|---:|']
    for k,s in physics.items():
        lines.append('|'+k+'|'+ '|'.join(f"{s[x]['mean']:.4g}" if s[x]['n_tasks'] else '无样本' for x in ('displacement_xy','path_length_xy','height_min','tilt_max_degrees','action_outside_fraction'))+'|')
    lines+=['','姿态由MuJoCo wxyz四元数计算。没有事前定义停滞/翻倒阈值，报告连续运动与姿态指标。动作限幅预测为离线辅助量，未改动执行方案。']
    lines+=['','## 动作限幅的离线预测诊断','',
        '同一实际执行动作序列，分别以原值与[-1,1]限幅值输入L1模型，并投影到相同接口目标空间。两者均与同一个真实终点比较；此处不重跑控制器，不构成限幅修复的任务成功率实验。','',
        '|接口/目标/分支|原动作预测—现实MSE [95% CI]|限幅动作预测—现实MSE [95% CI]|限幅减原值 [95% CI]|',
        '|---|---|---|---|']
    for k,s in clipping.items():
        lines.append(f"|{k}|{fmt(s['l1_action_reality_mse'])}|{fmt(s['clipped_action_reality_mse'])}|{fmt(s['clipped_minus_raw_reality_mse'])}|")
    lines+=['','即使限幅后预测更准确，也不能据此声称高层目标生成无问题或在线限幅规划会改善任务成功率。该检查只定位动作表示与环境实际控制之间可能存在的不一致。']
    (ROOT/'DESCRIPTIVE_DETAILS.md').write_text('\n'.join(lines)+'\n')
    if args.final or args.preview:plots_and_cases(rows,complete)
    print('DETAILS',len(complete),len(strata),flush=True)


def plots_and_cases(rows,complete):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=read(ROOT/'SUMMARY.json')['summary']
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True)
    for i,level in enumerate((1,2)):
        for j,kind in enumerate(('generated','reachable')):
            ax=axes[i,j]
            for offset,metric,color,label in ((-.12,'predicted_start_ratio','#3979b6','Initial prediction'),(.12,'actual_start_ratio','#d87925','Execution')):
                ss=[summary[f'L{level+1}_{kind}_{b}'][metric] for b in 'ABCD']
                y=np.array([s['mean'] for s in ss]);ci=np.array([s['ci95'] for s in ss])
                ax.errorbar(np.arange(4)+offset,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='o',capsize=3,color=color,label=label)
            ax.axhline(1,color='gray',ls='--',lw=1);ax.set_yscale('log')
            ax.set(title=f'L{level+1} to L{level}: {kind}',ylabel='Endpoint / start MSE',xticks=np.arange(4),xticklabels=['A original','B iterations','C restarts','D feedback'])
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    endpoints=[v for s in summary.values() for metric in ('predicted_start_ratio','actual_start_ratio')
               for v in s[metric].get('ci95',[]) if v>0]
    for ax in axes.flat:ax.set_ylim(min(endpoints)*.7,max(endpoints)*1.3)
    fig.suptitle(f'Fixed-goal branches: {len(complete)}/120 states; task means and 95% task-bootstrap intervals\nD initial prediction equals A; feedback prediction is reported separately')
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(ROOT/'branch_comparison.png',dpi=180);plt.close(fig)
    lookup={(r['id'],r['level'],r['kind'],r['branch'],r['repeat']):r for r in rows}
    candidates=[]
    for r in rows:
        if r['repeat']!=0 or r['kind']!='generated' or r['branch'] not in ('B','D'):continue
        a=lookup[(r['id'],r['level'],'generated','A',0)]
        if not eligible(r) or not eligible(a):continue
        dp=r['predicted_start_ratio']-a['predicted_start_ratio'];da=r['actual_start_ratio']-a['actual_start_ratio']
        if r['branch']=='B' and dp<0 and da>0:candidates.append(('search_prediction_execution_disagree',da,r))
        if r['branch']=='D' and da<0:candidates.append(('feedback_improves_execution',-da,r))
    selected=[]
    for level in (1,2):
        for category in ('search_prediction_execution_disagree','feedback_improves_execution'):
            pool=[x for x in candidates if x[0]==category and x[2]['level']==level]
            if pool:selected.append(max(pool,key=lambda x:x[1]))
    (ROOT/'cases').mkdir(exist_ok=True)
    lines=['# 配对案例：描述性极端样本','',f'基于当前完成的{len(complete)}/120个状态。','',
        '每接口分别选择一次“搜索降低预测误差但执行变差”和一次“反馈改善执行”的最大变化例子。选择不代表频率；同时列出两次重复，避免隐藏不稳定性。','']
    for category,_,r in selected:
        stem=f"{r['id']}_L{r['level']+1}_{r['branch']}"
        folder=ROOT/'results'/r['id'];details={}
        for branch in ('A',r['branch']):
            for rep in (0,1):details[(branch,rep)]=torch.load(folder/f"L{r['level']+1}_generated_{branch}_rep{rep}.pt",weights_only=False)
        fig,axs=plt.subplots(1,3,figsize=(11,3))
        start=details[('A',0)]['initial_info']['pixels'];axs[0].imshow(np.asarray(start).reshape(64,64,3));axs[0].axis('off');axs[0].set_title('Shared start')
        for ax,branch in zip(axs[1:],('A',r['branch'])):
            for rep in (0,1):
                state=details[(branch,rep)]['states'];ax.plot(state[:,0],state[:,1],'-o',ms=2,label=f'repeat {rep}')
                ax.scatter(state[0,0],state[0,1],marker='s',s=20)
            ax.axis('equal');ax.grid(alpha=.2);ax.set_title(f'{branch}: actual physical path');ax.legend(fontsize=8)
        fig.suptitle(stem);fig.tight_layout();fig.savefig(ROOT/'cases'/f'{stem}.png',dpi=160);plt.close(fig)
        lines += [f'## {stem}：{category}','','|分支|重复|起点目标MSE|预测残差|实际残差|预测—现实MSE|净位移|','|---|---:|---:|---:|---:|---:|---:|']
        for (branch,rep),result in details.items():
            m=result['metrics'];lines.append(f"|{branch}|{rep}|{m['start_mse']:.4g}|{m['predicted_start_ratio']:.4g}|{m['actual_start_ratio']:.4g}|{m['model_reality_mse']:.4g}|{m['displacement_xy']:.4g}|")
        lines+=['','高层latent没有已知目标物理坐标；图中轨迹只描述实际运动。',f'![实际轨迹](cases/{stem}.png)','']
    for level in (1,2):
        pool=[]
        for c in complete:
            w=next(x for x in c['witnesses'] if x['level']==level)
            row=lookup[(c['selection']['id'],level,'reachable','A',0)]
            if w['witness_macro_in_solver_bounds'] and not w['crosses_termination'] and eligible(row) and row['actual_start_ratio']>=1:
                pool.append((w['witness_interface_model_mse'],c,w))
        if not pool:continue
        _,c,w=max(pool,key=lambda x:x[0]);sid=c['selection']['id'];folder=ROOT/'results'/sid
        witness=torch.load(folder/f'L{level+1}_witness.pt',weights_only=False)
        a=torch.load(folder/f'L{level+1}_reachable_A_rep0.pt',weights_only=False)
        stem=f'{sid}_L{level+1}_reachable_witness'
        pictures=[a['initial_info']['pixels'],witness['execution'][0]['infos'][-1]['pixels'],a['execution'][-1]['infos'][-1]['pixels']]
        fig,axs=plt.subplots(1,3,figsize=(9,3))
        for ax,pic,title in zip(axs,pictures,('Shared start','Witness endpoint = real target','Planner A endpoint')):
            ax.imshow(np.asarray(pic).reshape(64,64,3));ax.axis('off');ax.set_title(title,fontsize=9)
        fig.suptitle(stem);fig.tight_layout();fig.savefig(ROOT/'cases'/f'{stem}.png',dpi=160);plt.close(fig)
        lines += [f'## {stem}：可达证据与规划执行','',
            '在证据宏动作属于求解域且A实际无进展的状态中，按证据同接口预测MSE选择最大者；是描述性极端样本。',
            f"合法证据动作同接口预测MSE为{w['witness_interface_model_mse']:.6g}；两次物理重放目标MSE为{w['replay_target_mse']}。",
            f"A预测目标MSE为{a['metrics']['predicted_mse']:.6g}，实际目标MSE为{a['metrics']['actual_mse']:.6g}。",
            '目标由真实合法动作产生，且物理重放一致，因此这个目标有可达证据；预测与实际差距不能仅用目标物理不可达解释。',
            f'![可达证据](cases/{stem}.png)','']
    (ROOT/'CASES.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
