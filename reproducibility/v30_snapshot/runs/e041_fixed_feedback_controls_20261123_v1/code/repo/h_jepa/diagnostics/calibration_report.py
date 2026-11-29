"""Task-clustered paired summaries; never treats candidate rows as independent."""
import argparse
import numpy as np
import torch
from calibration_common import ROOT, read, write


def aggregate(rows,key):
    tasks=sorted({r['task'] for r in rows})
    values=[]
    for task in tasks:
        rs=[r for r in rows if r['task']==task]
        # Average states within checkpoint, then fixed checkpoints within task.
        values.append(np.mean([np.mean([r[key] for r in rs if r['seed']==s]) for s in sorted({r['seed'] for r in rs})]))
    values=np.asarray(values)
    rng=np.random.default_rng(20261025)
    boots=values[rng.integers(0,len(values),(10000,len(values)))].mean(1)
    return dict(n_tasks=len(tasks),mean=float(values.mean()),ci95=np.quantile(boots,[.025,.975]).tolist(),
                task_values={str(t):float(v) for t,v in zip(tasks,values)})


def report(split):
    expected=[r for r in read(ROOT/'selection.json')['states'] if (r['split']=='test')==(split=='test')]
    expected=[r for r in expected if split=='test' or r['split']=='validation']
    rows=[];missing=[]
    for r in expected:
        path=ROOT/'eval'/r['id']/'COMPLETE.json'
        if not path.exists():missing.append(r['id']);continue
        rows.extend(read(path)['rows'])
    result=dict(split=split,expected_states=len(expected),completed_states=len(expected)-len(missing),
        complete=not missing,missing=missing,termination_policy='Fixed-deadline continuous simulator execution; terminal events flagged, all rows primary, pairwise nonterminal sensitivity.')
    if rows:
        arms=sorted({r['arm'] for r in rows})
        result['arms']={arm:aggregate([r for r in rows if r['arm']==arm],'actual_mse') for arm in arms}
        result['termination_rates']={a:float(np.mean([r['terminated'] for r in rows if r['arm']==a])) for a in arms}
        for r in rows:r['no_progress']=float(r['residual']>=1.)
        result['supplemental']={a:{k:aggregate([r for r in rows if r['arm']==a],k)
            for k in ('residual','no_progress','online_component_seconds')} for a in arms}
        comparisons=[('C','B_mechanism'),('D_same_candidates','C'),('D_budget','C'),('B_mechanism','A_prime'),('C','A')]
        result['paired']={};result['nonterminal_sensitivity']={}
        for a,b in comparisons:
            lookup={(r['id'],r['arm']):r for r in rows};pairs=[]
            for r in rows:
                if r['arm']!=a or (r['id'],b) not in lookup:continue
                ref=lookup[(r['id'],b)]
                pairs.append(dict(**{k:r[k] for k in ('id','task','seed')},difference=r['actual_mse']-ref['actual_mse'],
                    eligible=not r['terminated'] and not ref['terminated']))
            result['paired'][a+'-'+b]=aggregate(pairs,'difference')
            eligible=[r for r in pairs if r['eligible']]
            result['nonterminal_sensitivity'][a+'-'+b]=aggregate(eligible,'difference') if eligible else None
        result['budget']={a:dict(max_counted_flops=max(r['counted_flops'] for r in rows if r['arm']==a),
                mean_unused_flops=float(np.mean([r['unused_flops'] for r in rows if r['arm']==a]))) for a in arms}
        lookup={(r['id'],r['arm']):r for r in rows}
        mechanism=[dict(id=r['id'],task=r['task'],seed=r['seed'],state_error=r['state_error'],
            feedback_gain=lookup[(r['id'],'B_mechanism')]['actual_mse']-r['actual_mse']) for r in rows if r['arm']=='C']
        result['feedback_state_error_pairs']=mechanism
        result['mechanism_note']='Association is descriptive; state difficulty can confound state-error versus feedback-gain correlation.'
        if not missing and split=='test':
            freeze=read(ROOT/'FREEZE.json');dc=result['paired']['D_budget-C'];sc=result['paired']['D_same_candidates-C']
            delta=freeze['minimum_meaningful_mse_reduction']
            per_seed={}
            for seed in (42,43,44):
                rr=[r for r in rows if r['seed']==seed]
                means={a:np.mean([r['actual_mse'] for r in rr if r['arm']==a]) for a in ('C','D_budget')}
                per_seed[str(seed)]=float(means['D_budget']-means['C'])
            advance=dc['mean']<=-delta and dc['ci95'][1]<0 and sc['mean']<0 and sum(v<0 for v in per_seed.values())>=2
            result['full_task_gate']=dict(passed=bool(advance),minimum_reduction=delta,per_checkpoint_difference=per_seed,
                interpretation='Ready for separately frozen full-task development pilot' if advance else 'No automatic full-task launch; distinguish insufficient evidence from excluded practical benefit.')
    write(ROOT/f'{split.upper()}_RESULTS.json',result)
    lines=[f'# L2→L1 feedback and candidate calibration: {split}',
           f'Completed states: {result["completed_states"]}/{len(expected)}. Complete: {result["complete"]}.',
           'Task IDs are the resampling unit. Negative paired differences favor the first arm.',
           'Compute is registered dense/attention FLOPs, not all hardware instructions or wall time.']
    for name,v in result.get('paired',{}).items():lines.append(f'- {name}: mean {v["mean"]:.6g}, 95% CI {v["ci95"]}, tasks {v["n_tasks"]}.')
    if 'full_task_gate' in result:lines.append(str(result['full_task_gate']))
    (ROOT/f'{split.upper()}_RESULTS.md').write_text('\n\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['development','test'],default='test');args=ap.parse_args()
    report(args.split)
