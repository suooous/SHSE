"""CPU audit of raw artifacts before declaring the local experiment complete."""
import numpy as np
import torch
from calibration_common import ROOT, read, write, sha


def audit():
    selection=read(ROOT/'selection.json');freeze=read(ROOT/'FREEZE.json')
    assert sha(ROOT/'selection.json')==freeze['selection_sha256']
    assert sha(ROOT/'budget.json')==freeze['budget_sha256']
    for p,h in freeze['model_hashes'].items():assert sha(p)==h
    seen={};count=0
    for row in selection['states']:
        seen.setdefault(row['task'],set()).add(row['split'])
        folder=ROOT/'data'/row['id']
        assert read(folder/'COMPLETE.json')['passed']
        data=torch.load(folder/'dataset.pt',weights_only=False)
        assert data['selection']==row
        common=data['common'];pool=data['candidates']
        assert common['predicted_z5_saved_before_execution']
        assert torch.equal(common['b_info']['goal_embed_0'],common['c_info']['goal_embed_0'])
        assert torch.equal(common['b_info']['pixels'],common['c_info']['pixels'])
        assert set(common['b_info'])=={'pixels','embed_0','goal_embed_0','goal_embed_0_level',
            'goal_embed_0_in_upper_space','dense_upper_goal_projection','action_cost_weight',
            'cost_last_n','intermediate_cost_weight'}
        assert len(common['prefix']['actions'])==5 and pool['actions'].shape[0]==12
        for i,path in enumerate(data['execution_paths']):
            r=torch.load(path,weights_only=False)
            expected=float((r['actual']-common['c_info']['goal_embed_0']).float().square().mean())
            assert abs(expected-r['actual_mse'])<1e-7
            assert abs(float(data['actual_costs'][i])-r['actual_mse'])<1e-7
            assert r['steps']==5 and len(r['execution']['actions'])==5
            assert np.array_equal(r['sent_actions'],r['raw_actions'])
            assert np.array_equal(r['clipped_actions'],np.clip(r['raw_actions'],-1,1))
            count+=1
        if row['split']=='test':
            result=read(ROOT/'eval'/row['id']/'COMPLETE.json')
            arms={r['arm']:r for r in result['rows']}
            assert len(arms)==7 and all(r['steps']==10 for r in arms.values())
            for arm in ('A','B_budget','C','D_budget'):
                assert arms[arm]['counted_flops']<=arms[arm]['budget_cap']
            for arm in ('C','D_same_candidates'):
                rr=arms[arm]
                assert abs(rr['actual_mse']-float(data['actual_costs'][rr['selected_index']]))<1e-7
    assert all(len(s)==1 for s in seen.values())
    assert count==3600
    write(ROOT/'FINAL_VALIDATION.json',dict(passed=True,states=len(selection['states']),
        candidate_executions=count,test_states=sum(r['split']=='test' for r in selection['states']),
        fixed_candidate_labels_verified=True,task_split_verified=True,budget_caps_verified=True))


if __name__=='__main__':audit()
