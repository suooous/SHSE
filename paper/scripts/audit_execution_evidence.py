"""Read saved SHSE trajectories/events on CPU. No model or environment imports.

Run with an existing NumPy/Torch/Matplotlib Python environment. Outputs are
supporting material; original data, plots and primary inference stay intact.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[3]
OUT = PAPER / 'notes/evidence_alignment_v17_20261125'
SOURCES = {}


def read(path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == '.json':
        return json.loads(path.read_text())
    return torch.load(path, map_location='cpu', weights_only=False)


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rows_from(name):
    path = PAPER / 'data' / name
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return list(csv.DictReader(path.open()))


def descriptors():
    result = []
    for r in rows_from('e041_results.csv'):
        if r['arm'] not in ('B', 'FIXED', 'N1'):
            continue
        run = 'e041_fixed_feedback_controls_20261123_v1' if r['arm'] == 'N1' else 'e040_subgoal_commitment_20261122_v1'
        key = f"F_{r['arm']}_s{r['seed']}_t{r['task']}"
        result.append(dict(group='AntMaze', arm=r['arm'], seed=int(r['seed']), task=int(r['task']),
                           source_episode=int(r['task']), budget=350, expected=int(r['success']),
                           receipt=ROOT/'runs'/run/'done'/f'{key}.json'))
    for r in rows_from('e043_results.csv'):
        if r['group'] not in ('fourroom_l3', 'pusht_l3'):
            continue
        key = f"F_{r['group']}_s{r['checkpoint_seed']}_t{int(r['task']):02d}"
        run = ROOT/'runs/e043_fourroom_pusht_baselines_20261123_v1'
        result.append(dict(group=r['group'], arm='B', seed=int(r['checkpoint_seed']), task=int(r['task']),
                           source_episode=int(r['source_episode']), budget=210 if r['group']=='fourroom_l3' else 90,
                           expected=int(r['success']), receipt=run/'receipts'/f'{key}.json', attempt=run/'attempts'/key))
    for r in rows_from('e045_results.csv'):
        key = f"F_{r['group']}_{r['arm']}_s{r['seed']}_t{int(r['task']):02d}"
        run = ROOT/'runs/e045_shse_cross_environment_20261123_v1'
        result.append(dict(group=r['group'], arm=r['arm'], seed=int(r['seed']), task=int(r['task']),
                           source_episode=int(r['source_episode']), budget=210 if r['group']=='fourroom_l3' else 90,
                           expected=int(r['success']), receipt=run/'receipts'/f'{key}.json', attempt=run/'attempts'/key))
    assert len(result) == 1350
    assert len({(r['group'], r['arm'], r['seed'], r['task']) for r in result}) == 1350
    return sorted(result, key=lambda r: (r['group'], r['seed'], r['task'], r['arm']))


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    episodes, costs = [], []
    base_actions = {}
    for index, d in enumerate(descriptors()):
        receipt = read(d['receipt'])
        assert receipt['complete'] and not receipt.get('error')
        attempt = d.get('attempt') or Path(receipt['attempt'])
        trace = read(attempt/'trajectory.pt')
        flags = np.asarray(trace['flags'], dtype=bool)
        actions = np.asarray(trace['actions'])
        assert flags.shape == (d['budget'], 2) and len(actions) == d['budget']
        hits = np.flatnonzero(flags[:, 0])
        success_step = int(hits[0])+1 if len(hits) else None
        assert int(success_step is not None) == d['expected'] == int(receipt['success'])
        key = d['group'], d['seed'], d['task']
        if d['arm'] == 'B':
            base_actions[key] = actions
            first_difference = None
        else:
            base = base_actions[key]
            delta = np.any(actions != base, axis=tuple(range(1, actions.ndim)))
            differences = np.flatnonzero(delta)
            first_difference = int(differences[0]) if len(differences) else None
        event_path = attempt / ('COMMITMENT.pt' if d['group']=='AntMaze' else 'SHSE_EVENTS.pt')
        events = read(event_path) if event_path.exists() else None
        midpoints = [e for e in events if e['physical_step']%20 == 10] if events is not None else None
        computed = sum(bool(e.get('side_computed')) for e in events) if events is not None else None
        selected = sum(e.get('selected')=='hold' for e in events) if events is not None else None
        if computed is not None:
            assert computed == receipt['side_calls']
            assert all(e.get('side_restored') is True for e in events if e.get('side_computed'))
            if d['arm'] != 'B': assert selected == computed
        row = {k:d[k] for k in ('group','arm','seed','task','source_episode','budget')}
        row.update(success=d['expected'],first_success_step=success_step,first_action_difference=first_difference,
                   created_windows=sum(e.get('reason')=='created' for e in events) if events is not None else None,
                   midpoint_calls=len(midpoints) if midpoints is not None else None,
                   eligible_midpoints=sum(bool(e.get('eligible')) for e in midpoints) if midpoints is not None else None,
                   side_computed=computed,side_selected=selected,
                   midpoint_reasons=json.dumps(dict(Counter(e.get('reason') for e in midpoints))) if midpoints is not None else None,
                   native_seconds=receipt.get('native_seconds'),side_seconds=receipt.get('side_seconds'),
                   total_seconds=receipt.get('seconds',receipt.get('elapsed')))
        episodes.append(row)
        compute_path = attempt/'COMPUTE.pt'
        if compute_path.exists():
            for c in read(compute_path):
                rec = c['record']
                iterations = rec['n_iters']
                assert len(iterations)==1
                costs.append(dict(group=d['group'],arm=d['arm'],seed=d['seed'],task=d['task'],
                                  branch=c['branch'],level=c['level'],physical_step=c['physical_step'],
                                  horizon=rec['horizon'],num_samples=rec['num_samples'],iterations=iterations[0],
                                  candidate_updates=rec['num_samples']*iterations[0],wall_clock=rec['wall_clock']))
        if (index+1)%150 == 0: print('Audited', index+1, '/1350 saved episodes', flush=True)
    write_csv('EPISODE_AUDIT.csv',episodes)
    write_csv('COMPUTE_AUDIT.csv',costs)
    grouped=defaultdict(list)
    for r in episodes:grouped[r['group'],r['arm']].append(r)
    lookup={(r['group'],r['arm'],r['seed'],r['task']):r for r in episodes}
    curves=[]; summary=[]; pairs=[]
    for (group,arm), rows in sorted(grouped.items()):
        assert len(rows)==150
        budget=rows[0]['budget']
        for step in range(budget+1):
            hits=sum(r['first_success_step'] is not None and r['first_success_step']<=step for r in rows)
            curves.append(dict(group=group,arm=arm,physical_step=step,success=hits,n=150,rate=hits/150))
        item=dict(group=group,arm=arm,n=150,success=sum(r['success'] for r in rows),
                  episodes_with_selected_side=(sum(r['side_selected']>0 for r in rows)
                      if all(r['side_selected'] is not None for r in rows) else None),
                  episodes_with_action_difference=sum(r['first_action_difference'] is not None for r in rows))
        for field in ('created_windows','midpoint_calls','eligible_midpoints','side_computed','side_selected','native_seconds','side_seconds','total_seconds'):
            values=[r[field] for r in rows if r[field] is not None]
            item[field+'_mean']=sum(values)/len(values) if values else None
        item['midpoint_reasons']=dict(sum((Counter(json.loads(r['midpoint_reasons'])) for r in rows if r['midpoint_reasons']),Counter()))
        summary.append(item)
        if arm!='B':
            both=rescue=loss=neither=0
            for r in rows:
                b=lookup[group,'B',r['seed'],r['task']]['success']
                both+=b==1 and r['success']==1;rescue+=b==0 and r['success']==1
                loss+=b==1 and r['success']==0;neither+=b==0 and r['success']==0
            pairs.append(dict(group=group,arm=arm,both_success=both,rescue=rescue,loss=loss,both_failure=neither))
    write_csv('SUCCESS_CURVES.csv',curves)
    write_csv('PAIRED_OUTCOMES.csv',pairs)
    costgroups=defaultdict(list)
    for r in costs:costgroups[r['group'],r['arm'],r['branch'],r['level']].append(r)
    costsummary=[]
    for key,rs in sorted(costgroups.items()):
        costsummary.append(dict(group=key[0],arm=key[1],branch=key[2],level=key[3],calls=len(rs),
                                actual_iterations=sum(r['iterations'] for r in rs),
                                candidate_updates=sum(r['candidate_updates'] for r in rs),
                                logged_solve_seconds=sum(r['wall_clock'] for r in rs)))
    write_csv('COMPUTE_SUMMARY.csv',costsummary)
    # Planning sensitivity for the ACTUAL main instance; no new hypothesis test.
    ds=np.array([np.mean([lookup['AntMaze','FIXED',s,t]['success']-lookup['AntMaze','B',s,t]['success']
                         for s in (42,43,44)]) for t in range(50)])
    sd=float(ds.std(ddof=1));z=NormalDist().inv_cdf(.975);zp=NormalDist().inv_cdf(.8)
    precision=dict(comparison='persistent minus B, three fixed models averaged within task',n_tasks=50,
                   paired_mean=float(ds.mean()),task_sd=sd,task_differences=ds.tolist(),
                   approx_95_halfwidth=z*sd/math.sqrt(50),
                   normal_approx_80_power_n={str(delta):math.ceil(((z+zp)*sd/delta)**2) for delta in (.03,.04,.05)},
                   precision_halfwidth_n={str(h):math.ceil((z*sd/h)**2) for h in (.03,.04,.05)},
                   limitation='Historical design-panel plug-in sensitivity; not validated prospective power. Fixed checkpoints; task-source dependence unverified.')
    taskfile=ROOT/'runtime/repo/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt'
    taskdata=read(taskfile);info=taskdata['task_info']
    taskaudit=dict(path=str(taskfile.relative_to(ROOT)),tasks=len(taskdata['data']),
                   metadata={k:v for k,v in info.items() if k!='tasks'},
                   existing_task_ids=taskdata['episodes_idx'],
                   available_ant_task_files=[str(x.relative_to(ROOT)) for x in taskfile.parent.glob('*.pt')],
                   independent_confirmation_bank_verified=False,
                   reason='Only existing 50-task official panel in this asset directory; new bank not generated or audited. Generator uses expert-completion filtering; training/source overlap not fully audited.')
    (OUT/'OFFLINE_AUDIT.json').write_text(json.dumps(dict(scope='L0 saved CPU-only evidence, no new inference or simulation',
        episodes=1350,groups=summary,pairs=pairs,planning_sensitivity=precision,task_source_audit=taskaudit,
        missing_fields={'E043_B':['side-event coverage','native-side timing','COMPUTE.pt branch log']},
        caveats=['Curves truncate fixed original-policy episodes, not evaluation-budget reruns.',
                 'Strict action differences include subsequent state divergence, not isolated local causal effects.',
                 'Logged native/side computations and concurrent worker time include discarded branches; no standalone speed or FLOP claim.',
                 'Primary frozen confidence intervals unchanged; no pointwise curve testing.']),indent=2)+'\n')
    (OUT/'SOURCE_SHA256.json').write_text(json.dumps(SOURCES,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.0),layout='constrained')
    for ax,group,title in zip(axes,('AntMaze','fourroom_l3','pusht_l3'),('AntMaze','FourRoom','Push-T')):
        for arm,label in [('B','Native'),('FIXED','SHSE persistent'),('N1','SHSE refreshed')]:
            rs=[r for r in curves if r['group']==group and r['arm']==arm]
            ax.step([r['physical_step'] for r in rs],[100*r['rate'] for r in rs],where='post',label=label)
        ax.set(title=title,xlabel='Physical steps',ylabel='Cumulative success (%)',ylim=(0,100));ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(OUT/'success_curves.pdf');fig.savefig(OUT/'success_curves.png',dpi=180);plt.close(fig)
    print('Complete: 1350 saved episodes; source hashes',len(SOURCES),'main-instance planning SD',sd,flush=True)


if __name__ == '__main__':main()
