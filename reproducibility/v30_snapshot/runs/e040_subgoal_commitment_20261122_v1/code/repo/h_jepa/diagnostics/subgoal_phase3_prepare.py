"""Freeze a mechanism-analysis sample before any stage-three branch runs."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from subgoal_phase2_report import ROOT as BASE, collect, write

ROOT = BASE.parent / 'subgoal_stage3_20261024'


def main():
    assert not (ROOT/'selection.json').exists(), 'Do not replace a frozen selection'
    ROOT.mkdir(exist_ok=True)
    for name in ('states', 'results', 'logs', 'source'):
        (ROOT/name).mkdir(exist_ok=True)
    episodes, _, rows = collect(BASE/'results')
    assert len(episodes) == 150
    lookup = {(r['seed'], r['task'], r['step'], r['interface']):r for r in rows if r['eligible']}
    pools = []
    cuts = {}
    for seed in (42,43,44):
        pool = []
        for (s,t,step,interface), low in lookup.items():
            if s!=seed or interface!='L2->L1': continue
            high=lookup.get((s,t,step,'L3->L2'))
            if high is None: continue
            pool.append(dict(seed=s,task=t,step=step,gpu=int(low['gpu']),success=low['success'],
                stage=min(step//100,2),l2_pred=low['predicted_start_ratio'],
                l2_actual=low['actual_start_ratio'],l3_pred=high['predicted_start_ratio'],
                actual_bin=int(low['actual_start_ratio']>=.5)+int(low['actual_start_ratio']>=1)))
        cuts[str(seed)]={key:np.quantile([x[key] for x in pool],[1/3,2/3]).tolist()
                         for key in ('l2_pred','l3_pred')}
        for x in pool:
            for key,thresholds in cuts[str(seed)].items():
                x[key+'_bin']=int(np.searchsorted(thresholds,x[key],side='right'))
        pools.extend(pool)
    rng=np.random.default_rng(20261024)
    selected=[]
    for seed in (42,43,44):
        counts=Counter();episodes_used=Counter();used=set()
        # Exact 10 per GPU/outcome quadrant. Global marginal balancing covers
        # temporal stage, both prediction tertiles, and execution residual bins.
        for cycle in range(10):
            for gpu,success in ((0,False),(3,True),(0,True),(3,False)):
                pool=[x for x in pools if x['seed']==seed and x['gpu']==gpu and x['success']==success
                      and (x['task'],x['step']) not in used and episodes_used[x['task']]<2]
                assert pool,(seed,gpu,success)
                dims=('stage','l2_pred_bin','l3_pred_bin','actual_bin')
                score=[sum(1/(1+counts[(k,x[k])]) for k in dims)+rng.uniform(0,.05) for x in pool]
                x=dict(pool[int(np.argmax(score))]);selected.append(x)
                used.add((x['task'],x['step']));episodes_used[x['task']]+=1
                counts.update((k,x[k]) for k in dims)
    assert len(selected)==120
    # 10 pilot states, all three checkpoints, five per GPU; no repeated episode.
    pilot=[];pilot_episodes=set();pc=Counter()
    schedule=[(42,3),(43,0),(44,3),(42,0),(43,3),(44,0),(42,3),(43,0),(44,3),(42,0)]
    for seed,gpu in schedule:
        pool=[x for x in selected if x['seed']==seed and x['gpu']==gpu and (seed,x['task']) not in pilot_episodes]
        dims=('success','stage','actual_bin','l3_pred_bin')
        x=max(pool,key=lambda x:sum(1/(1+pc[(k,x[k])]) for k in dims))
        pilot.append((seed,x['task'],x['step']));pilot_episodes.add((seed,x['task']))
        pc.update((k,x[k]) for k in dims)
    hashes={}
    for seed,task in sorted({(x['seed'],x['task']) for x in selected}):
        path=BASE/'results'/f'seed{seed}'/f'task_{task:03d}_trace.pt'
        with path.open('rb') as f:hashes[str(path)]=hashlib.file_digest(f,'sha256').hexdigest()
        tr=torch.load(path,weights_only=False)
        for x in [a for a in selected if (a['seed'],a['task'])==(seed,task)]:
            step=x['step'];x['id']=f'seed{seed}_task{task:03d}_step{step:03d}'
            x['pilot']=(seed,task,step) in pilot
            x['pilot_order']=pilot.index((seed,task,step)) if x['pilot'] else None
            snap=next(s for s in tr['snapshots'] if s['step']==step)
            entries={p['level']:p for p in tr['plans'] if p['env_step']==step}
            assert all(level in entries for level in (1,2,3))
            payload=dict(selection=x,snapshot=snap,entries=entries,
                source_trace=str(path),source_sha256=hashes[str(path)],
                baseline_execution={k:tr[k][step:step+21] for k in ('states','pixels','integration')},
                baseline_actions=tr['actions'][step:step+20])
            torch.save(payload,ROOT/'states'/f"{x['id']}.pt")
    write(ROOT/'selection.json',dict(seed=20261024,states=selected,tertile_cutoffs=cuts,
        eligible_paired_pool=len(pools),max_states_per_episode=2,
        source_trace_hashes=hashes,pilot_ids=[next(x['id'] for x in selected
            if (x['seed'],x['task'],x['step'])==p) for p in pilot]))
    print('FROZEN',len(selected),'states',len(hashes),'episodes','pilot',10)


if __name__=='__main__': main()
