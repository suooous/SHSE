"""Final independent structural and numerical validation of completed outputs."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage1_20261023')


def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b,equal_nan=True) if a.dtype.kind not in 'OUS' else np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list,deque)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float) and math.isnan(a):return isinstance(b,float) and math.isnan(b)
    return a==b


def main():
    rows=[];cost_checks=[]
    for gpu in (0,3):
        for rep in (0,1):
            for task in (0,5,9):
                folder=ROOT/f'gpu{gpu}_rep{rep}'
                stem=f'task_{task:02d}'
                trace=torch.load(folder/f'{stem}_trace.pt',weights_only=False)
                bank=torch.load(ROOT/f'bank/{stem}.pt',weights_only=False)
                snapshot=trace['snapshots'][0]
                checks={'full_environment_context_exact':equal(snapshot['environment'],bank['environment']),
                        'full_initial_rng_exact':equal(snapshot['rng'],bank['rng']),
                        'full_initial_state_exact':np.array_equal(trace['integration'][0],bank['environment']['integration']),
                        'actions_350':len(trace['actions'])==350,
                        'states_351':len(trace['integration'])==351}
                assert all(checks.values()),(gpu,rep,task,checks)
                lookup={(r['env_step'],r['level']):r for r in trace['plans']}
                measurement=json.loads((folder/f'{stem}_measure.json').read_text())
                diffs=[]
                for row in measurement['rows']:
                    if row['source']!='generated':continue
                    level=1 if row['interface']=='L2->L1' else 2
                    entry=lookup[(row['step'],level)]
                    expected=entry['final_costs'].min().item()/entry['input']['goal_embed_0'].shape[-1]
                    diffs.append(abs(expected-row['predicted_mse']))
                    assert row['projected_frames']==2
                    assert row['horizon']==2
                assert max(diffs)<1e-5,(gpu,rep,task,max(diffs))
                rows.append({'gpu':gpu,'rep':rep,'task':task,**checks})
                cost_checks.append({'gpu':gpu,'rep':rep,'task':task,'n':len(diffs),'max_abs_mse_difference':max(diffs)})
    audits=[]
    for gpu in (0,3):
        gate=json.loads((ROOT/f'logging_gate_gpu{gpu}.json').read_text())
        assert len(gate)==3 and all(all(v for k,v in r.items() if k!='task') for r in gate)
        audit=json.loads((ROOT/f'closed_loop_logging_audit_gpu{gpu}.json').read_text())
        assert len(audit)==15 and all(all(v for k,v in r.items() if k not in ('task','step')) for r in audit)
        audits.append({'gpu':gpu,'initial_logging_on_off':len(gate),'saved_planning_replays':len(audit)})
    branch_rows=[];branch_count=0;witness_count=0
    for task in (0,5,9):
        for step in (0,100):
            stem=f'task_{task:02d}_step_{step:03d}'
            b=json.loads((ROOT/'branches'/f'{stem}.json').read_text())
            data=torch.load(ROOT/'branches'/f'{stem}.pt',weights_only=False)
            assert b['noise']['physical_state_unchanged']
            for key,result in data['detail'].items():
                m=result['metrics']
                if key.endswith('_evidence'):
                    assert m['physical_replay_exact']
                    assert np.abs(result['evidence']['actions']).max()<=1
                    witness_count+=1
                    continue
                for name in ('predicted_mse','actual_mse','model_reality_mse','start_mse'):
                    assert np.isfinite(m[name]) and m[name]>=0
                duration=sum(len(x['actions']) for x in result['execution'])
                assert duration==(10 if key.startswith('L2_') else 20)
                if key.startswith('L2_generated'):
                    assert m['original_selected_actions_exact'] and m['original_physics_exact']
                branch_count+=1
            branch_rows.append({'task':task,'step':step,'finite':True,'deadlines_correct':True,'witness_replay_exact':True})
    assert branch_count==60 and witness_count==12,(branch_count,witness_count)
    hashes=json.loads((ROOT/'protected_manifest.json').read_text())
    changed=[p for p,h in hashes.items() if hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()!=h]
    assert not changed,changed
    scripts=Path(__file__).parent
    code_hashes={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in scripts.glob('*.py')}
    result={'status':'complete','episodes':rows,'cost_alignment':cost_checks,'logging_audits':audits,
            'branch_states':branch_rows,'branch_runs':branch_count,'witnesses':witness_count,
            'protected_files':len(hashes),'protected_files_changed':changed,'analysis_code_sha256':code_hashes}
    (ROOT/'FINAL_VALIDATION.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'status':'complete','episodes':len(rows),'branch_runs':branch_count,'witnesses':witness_count,'protected_files':len(hashes)}))


if __name__=='__main__':main()
