"""Resume unchanged experiments with direct audit of batch-size roundoff.

The original 1e-5 check is retained. Outliers require replaying the saved
selected action at both original batch sizes, not a looser error threshold.
"""
import gc
import json

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import subgoal_phase2 as phase2
from subgoal_phase1 import build_policy, cpu, fake_env, pe, save_json


def validate_measurement(path):
    trace = torch.load(path, weights_only=False)
    measurement = json.loads(path.with_name(path.stem.replace('_trace','_measure')+'.json').read_text())
    lookup = {(entry['env_step'],entry['level']):entry for entry in trace['plans']}
    differences, outliers = [], []
    for row in measurement['rows']:
        if row['source'] != 'generated':
            continue
        level = 1 if row['interface']=='L2->L1' else 2
        entry = lookup[(row['step'],level)]
        expected = entry['final_costs'].min().item()/entry['input']['goal_embed_0'].shape[-1]
        difference = abs(expected-row['predicted_mse'])
        differences.append(difference)
        assert row['projected_frames']==2 and row['horizon']==2, row
        assert all(np.isfinite(value) for key,value in row.items() if key.endswith(('mse','ratio'))), row
        if difference >= 1e-5:
            outliers.append((row,entry,expected))
    assert differences
    audits=[]
    if outliers:
        cfg=phase2.config(trace['seed'])
        model=pe.load_model(cfg).eval().requires_grad_(False)
        policy=build_policy(cfg,model,fake_env())
        try:
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                for row,entry,expected in outliers:
                    solver=policy.solver.level_solvers[entry['level']]
                    d=entry['input']['goal_embed_0'].shape[-1]
                    audit=dict(step=row['step'],level=entry['level'],saved_batch_mse=expected,
                               saved_single_mse=row['predicted_mse'])
                    for samples in (1,entry['compute']['num_samples']):
                        expanded=solver._expand_info_dict_for_samples(cpu(entry['input']),
                            start_idx=0,end_idx=1,num_samples=samples)
                        expanded['cost_last_n']=solver._config.cost_last_n
                        expanded['intermediate_cost_weight']=solver._config.intermediate_cost_weight
                        actions=entry['output']['actions'].cuda().unsqueeze(1).repeat(1,samples,1,1)
                        value=float(solver.model.get_cost(expanded,actions)[0,0])/d
                        reference=row['predicted_mse'] if samples==1 else expected
                        assert abs(value-reference)<1e-7,(trace['seed'],trace['task'],row['step'],samples,value,reference)
                        audit[f'replayed_mse_batch{samples}']=value
                    pred=solver._rollout_final_actions(cpu(entry['input']),entry['output']['actions'])
                    error=float((pred['predicted_embed_0']-entry['output']['predictions']['predicted_embed_0']).abs().max())
                    assert error<1e-6,error
                    audit['selected_prediction_replay_max_abs']=error
                    audits.append(audit)
        finally:
            del policy,model
            gc.collect()
            torch.cuda.empty_cache()
    save_json(path.with_name(path.stem.replace('_trace','_validation')+'.json'),
              dict(generated_rows=len(differences),max_cost_mse_difference=max(differences),
                   batch_roundoff_audits=audits,passed=True,validation_version='direct-replay-v2'))
    if audits:
        print('BATCH_ROUNDOFF_AUDIT_PASS',trace['seed'],trace['task'],audits,flush=True)


if __name__=='__main__':
    phase2.validate_measurement=validate_measurement
    phase2.main()
