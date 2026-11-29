"""Static scientific plots, with task/state rather than planning calls as units."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage1_20261023')
s=json.loads((ROOT/'SUMMARY.json').read_text())
colors={0:'#1778ab',5:'#c65d19',9:'#557e32'}
fig,axes=plt.subplots(1,3,figsize=(14,4.4),constrained_layout=True)
a=axes[0]
for task in (0,5,9):
    groups=[r for r in s['group_stats'] if r['task']==task and r['interface']=='L2->L1']
    x=[r['predicted_start_ratio']['median'] for r in groups]
    y=[r['actual_start_ratio']['median'] for r in groups]
    a.scatter(x,y,label=f'Task {task}',color=colors[task],s=48,alpha=.85)
a.plot([.01,2],[.01,2],color='0.6',ls='--',lw=1)
a.set(xscale='log',yscale='log',xlabel='Predicted residual / initial error',ylabel='Actual residual / initial error',
      title='L2 targets: each point = one episode median',xlim=(.02,1.2),ylim=(.02,1.2))
a.legend(frameon=False)
for a,level in zip(axes[1:],(1,2)):
    selected=[r for r in s['branches'] if r.get('level')==level and r.get('feedback')==(level==2) and 'actual_mse' in r]
    for idx,(task,step) in enumerate((t,st) for t in (0,5,9) for st in (0,100)):
        vals=[]
        for kind in ('generated','reachable'):
            x=[r['actual_start_ratio'] for r in selected if (r['task'],r['step'],r['target_kind'])==(task,step,kind)]
            if not x:break
            vals.append((np.mean(x),np.min(x),np.max(x)))
        if len(vals)!=2:continue
        means=np.array([v[0] for v in vals]);low=np.array([v[1] for v in vals]);high=np.array([v[2] for v in vals])
        offset=(idx-2.5)*.025
        a.errorbar(np.array([0,1])+offset,means,yerr=[means-low,high-means],color=colors[task],
                   marker='o' if step==0 else 's',lw=1,alpha=.8,capsize=3,label=f'{task}/{step}')
    a.axhline(1,color='0.6',ls='--',lw=1)
    a.set(yscale='log',xticks=[0,1],xticklabels=['Generated target','Reachable control'],
          ylabel='Actual residual / initial error',title=f'L{level+1} target, {10 if level==1 else 20} steps'+(' with feedback' if level==2 else ''))
    a.grid(axis='y',alpha=.15)
fig.savefig(ROOT/'phase1_summary.png',dpi=180)
fig.savefig(ROOT/'phase1_summary.pdf')
print(ROOT/'phase1_summary.png')
