"""Independent reviewer's pre-frozen CPU evidence gate for E048/E049.

No model forward, simulator, job dispatch or scientific outcome selection occurs here.
Successful execution means the declared raw engineering evidence satisfies reviewed rules;
it is explicitly an automated evidence check, not a fresh human review.
"""
import json, time, shutil
from pathlib import Path
import numpy as np
import torch
from io_utils import ROOT, W, read, write, sha, load, digest, now, storage, verify


def same_trace(a, b):
    for field in ('states', 'actions', 'flags', 'input_hashes'):
        assert digest(a[field]) == digest(b[field]), ('reference mismatch', field)


def prefix(a, b, length):
    for field,n in [('states',length+1),('actions',length),('input_hashes',length+1)]:
        assert digest(a[field][:n]) == digest(b[field][:n]), ('prefix mismatch',field,length)


def actual_actions(output, process, length):
    selected = output['actions'][:, :length//5].reshape(1,length,-1).numpy()
    if 'action' in process:
        return np.asarray([process['action'].inverse_transform(selected[:,i]) for i in range(length)])
    return selected.transpose(1,0,2)


def main():
    torch.set_num_threads(1)
    verify()
    cfg=read(ROOT/'CONFIG.json');experiment=cfg['experiment'];assert experiment in ('E048','E049')
    declaration=read(ROOT/'DESIGN_ACCEPTANCE.json')
    assert declaration['engineering_allowed'] is True
    assert declaration['auto_gate2_review_sha']==sha(Path(__file__)), 'automated reviewer rules not frozen'
    for field,file in [('code_manifest_sha','CODE_MANIFEST.json'),('protocol_manifest_sha','PROTOCOL_MANIFEST.json'),('jobs_sha','JOBS.json')]:
        assert declaration[field]==sha(ROOT/file), ('stale design review',field)
    assert read(ROOT/'ENGINEERING_EXITED.json')['complete'] is True
    validation=read(ROOT/'ENGINEERING_VALIDATION.json');assert validation['passed'] is True
    assert validation['manifest_sha']==sha(ROOT/'CODE_MANIFEST.json')
    jobs=read(ROOT/'JOBS.json');formal={k:j for k,j in jobs.items() if j['phase']=='formal'}
    assert len(formal)==450
    assert all(not (ROOT/'receipts'/f'{key}.json').exists() and not (ROOT/'attempts'/key).exists() for key in formal), 'formal must not precede engineering gate'
    assert len({(j['seed'],j['task'],j['arm']) for j in formal.values()})==450
    assert {j['seed'] for j in formal.values()}=={42,43,44}
    assert {j['task'] for j in formal.values()}==set(range(50))
    assert all(len({j['gpu'] for j in formal.values() if j['seed']==s and j['task']==t})==1 for s in (42,43,44) for t in range(50))
    for file,h in read(ROOT/'BANK_MANIFEST.json').items(): assert sha(file)==h, ('bank drift',file)
    engine={k:j for k,j in jobs.items() if j['phase']=='engineering'};assert len(engine)==17
    receipt_map={};traces={};events_map={};solve_map={};evidence_shas={}
    controls=initializations=0;full_times=[];full_sizes=[]
    for key,job in engine.items():
        path=ROOT/'receipts'/f'{key}.json';r=read(path);assert r['job']==job
        receipt_map[key]=r;out=Path(r['attempt']);trace=load(out/'trajectory.pt');traces[key]=trace
        evidence_shas[str(path)]=sha(path)
        assert sha(out/'trajectory.pt')==r['trajectory_sha'];evidence_shas[str(out/'trajectory.pt')]=r['trajectory_sha']
        assert len(trace['actions'])==len(trace['flags'])==r['steps'] and len(trace['states'])==r['steps']+1
        assert np.isfinite(trace['actions']).all() and np.isfinite(trace['states']).all()
        controls+=r['steps'];initializations+=r['initialization_steps']
        events=load(out/'SHSE_EVENTS.pt');events_map[key]=events;evidence_shas[str(out/'SHSE_EVENTS.pt')]=sha(out/'SHSE_EVENTS.pt')
        if job.get('expected_stop'):
            assert r['complete'] is False and r['error'] and r['steps']==job['stop_at']==7
            continue
        assert r['complete'] is True and r['error'] is None and r['steps']==job.get('limit',350)
        assert len(trace['input_hashes'])==r['steps']
        assert int(any(bool(v[0]) for v in trace['flags']))==int(r['success'])
        if job.get('raw_native'):
            assert not events
            continue
        identity=load(out/'identity.pt');process=identity['process'];assert identity['num_levels']==(2 if experiment=='E048' else 3)
        native=[e for e in events if e['kind']=='native'];middle=[e for e in events if e['kind']=='midpoint']
        computed=[e for e in middle if e.get('output') is not None]
        assert len(computed)==r['side_calls']
        assert all(e['side_restored'] is True for e in middle)
        assert len([v for v in trace['solves'] if v['branch']=='midpoint'])==len(computed)*(1 if experiment=='E048' else 2)
        bystep={}
        for row in trace['solves']:
            p=out/'solves'/(row['key']+'.pt');v=load(p);evidence_shas[str(p)]=sha(p)
            assert v['physical_step']==row['step'] and v['level']==row['level']
            assert len(v['costs'])==len(v['grad_norms'])>0 and np.isfinite(v['grad_norms']).all()
            if v['branch']=='midpoint': assert max(v['grad_norms'])>1e-8
            assert {0,1,'last'} <= set(v['snapshots'])
            assert v['initial'].shape[1]==(25 if experiment=='E048' and v['level']==1 else 200 if experiment=='E048' else 400 if v['level']==3 else 100)
            assert torch.isfinite(v['initial']).all() and torch.isfinite(v['final']).all() and torch.isfinite(v['final_costs']).all()
            assert len(v['costs'])==int(v['record']['n_iters'][0]) and len(v['costs'])<=90
            bystep[(row['step'],row['level'],row['branch'])]=v
        solve_map[key]=bystep
        assert all(e['physical_step']%10==0 or not e['eligible'] for e in native)
        if experiment=='E048':
            assert all(e['physical_step']%10==5 and e['deadline']==e['physical_step']+5 for e in middle)
            if job['arm']=='B':assert not computed
            else:assert computed
            for e in computed:
                t=e['physical_step'];v=bystep[(t,1,'midpoint')]
                assert e['horizon']==1 and e['prediction_step']==e['target_nominal_step']==e['deadline']==t+5
                assert v['input']['dense_upper_goal_projection'] and v['config']['cost_last_n']==1 and v['input']['action_cost_weight']==0
                assert v['initial'].shape[2:]==(1,40)
                assert digest(v['input']['goal_embed_0'])==e['goal_hash']
                selected=actual_actions(e['output'],process,5);n=min(5,r['steps']-t)
                assert np.array_equal(selected[:n],trace['actions'][t:t+n]), ('side action mismatch',key,t)
                if job['arm']=='G':
                    boundary=load(out/'boundaries'/f'{t:04d}.pt')
                    tail=torch.stack(boundary['buffer']).transpose(0,1).reshape(1,1,1,40)
                    assert e['candidate_count']==25 and e['optimized_candidate_count']==24
                    st=e['fixed_tail'];assert st['max_drift']==0 and st['max_original_slot_gradient']==0
                    assert st['original_slot_gradient_calls']==len(v['costs'])
                    assert st['evaluations']==len(v['costs'])+1
                    for tensor in [v['initial'],v['final'],*v['snapshots'].values()]:assert torch.equal(tensor[:,:1],tail), ('fixed tail drift',key,t)
                    if st['selected']:
                        assert torch.equal(e['output']['actions'][:,:1],tail[:,0])
                        assert np.array_equal(selected[:n],actual_actions({'actions':tail[:,0]},process,5)[:n])
        else:
            if job['arm']=='B':assert not computed
            else:assert computed
            window_goals={};actual={e['physical_step'] for e in computed}
            for e in computed:
                t,start=e['physical_step'],e['window_start']
                assert t in (start,start+10) and start%20==0
                assert e['deadline']==e['target_nominal_step']==start+20 and e['prediction_step']==t+10
                assert e['remaining_to_goal_deadline']==start+20-t
                assert e['horizon']==1 and e['level']==2 and e['execution_steps']==10
                assert e['window_position']==('start' if t==start else 'midpoint')
                assert e['native_full_chain_retained'] is True and e['terminal_cost_last_n']==1
                assert e['upper_output']['actions'].shape[1:]==(1,4) and e['output']['actions'].shape[1:]==(2,40)
                assert torch.equal(e['upper_input']['goal_embed_0'],e['target'])
                assert digest(e['upper_input']['goal_embed_0'])==e['goal_hash']
                assert e['upper_input']['dense_upper_goal_projection'] and e['upper_input']['goal_embed_0_level']==3
                assert not e['lower_input']['dense_upper_goal_projection'] and e['lower_input']['goal_embed_0_level']==2
                assert torch.equal(e['lower_input']['goal_embed_0'],e['upper_output']['predictions']['predicted_embed_0'][:,1:2])
                assert e['goal_hash']==window_goals.setdefault(start,e['goal_hash'])
                assert [v['level'] for v in e['compute']]==[2,1] and [v['horizon'] for v in e['compute']]==[1,2]
                if job['arm']=='ALT':assert t==start+10
                l2=bystep[(t,2,'midpoint')];l1=bystep[(t,1,'midpoint')]
                assert l2['initial'].shape[2:]==(1,4) and l1['initial'].shape[2:]==(2,40)
                selected=actual_actions(e['output'],process,10);n=min(10,r['steps']-t)
                assert np.array_equal(selected[:n],trace['actions'][t:t+n]), ('side action mismatch',key,t)
            for e in native:
                if e['eligible'] and (job['arm']=='ALWAYS' or (job['arm']=='ALT' and e['physical_step']%20==10)):
                    assert e['physical_step'] in actual
            if job['arm']=='ALWAYS' and r['steps']>=20:
                first=next(e for e in computed if e['physical_step']==0);second=next(e for e in computed if e['physical_step']==10)
                assert first['goal_hash']==second['goal_hash']
                assert digest(first['upper_input']['goal_action'])==digest(second['upper_input']['goal_action'])
        if r['steps']==350:
            full_times.append(r['elapsed']);full_sizes.append(sum(p.stat().st_size for p in out.rglob('*') if p.is_file()))
    assert controls==1767 and initializations==85, ('unexpected fixed engineering budget',controls,initializations)
    assert controls<=cfg['engineering_max_steps'] and controls+initializations+450*355<=cfg['total_max_steps']
    def choose(arm,seed=42):
        return next(k for k,j in engine.items() if j['arm']==arm and j['seed']==seed and j['task']==0 and not j.get('raw_native') and not j.get('expected_stop'))
    raw=next(k for k,j in engine.items() if j.get('raw_native'))
    b42=choose('B');assert receipt_map[raw]['steps']==receipt_map[b42]['steps']==350
    same_trace(traces[raw],traces[b42])
    history=read(ROOT/'HISTORICAL_ENGINEERING_REFERENCES.json')
    oldarm='S' if experiment=='E048' else 'ALT';oldkey=oldarm+':42:0';ref=history[oldkey]
    assert sha(ref['receipt'])==ref['receipt_sha'];previous=read(ref['receipt']);reference=load(Path(previous['attempt'])/'trajectory.pt')
    refkey=choose(oldarm);assert receipt_map[refkey]['steps']==350
    same_trace(traces[refkey],reference)
    evidence_shas[str(ref['receipt'])]=ref['receipt_sha'];evidence_shas[str(Path(previous['attempt'])/'trajectory.pt')]=sha(Path(previous['attempt'])/'trajectory.pt')
    for seed in (42,43,44):
        b=traces[choose('B',seed)]
        if experiment=='E048':
            s=traces[choose('S',seed)];g=traces[choose('G',seed)];prefix(b,s,5);prefix(b,g,5)
            ss=solve_map[choose('S',seed)][(5,1,'midpoint')];gg=solve_map[choose('G',seed)][(5,1,'midpoint')]
            assert torch.equal(ss['initial'][:,1:],gg['initial'][:,1:]), 'shared Gaussian mismatch'
            assert torch.equal(ss['input']['embed_0'],gg['input']['embed_0']) and torch.equal(ss['input']['goal_embed_0'],gg['input']['goal_embed_0'])
        else:
            alt=traces[choose('ALT',seed)];always=traces[choose('ALWAYS',seed)];prefix(b,alt,10)
            assert digest(b['states'][:1])==digest(always['states'][:1]) and b['input_hashes'][0]==always['input_hashes'][0]
    special=choose('G' if experiment=='E048' else 'ALWAYS')
    assert receipt_map[special]['steps']==350
    assert any(e['kind']=='native' and not e['eligible'] for e in events_map[special]), 'missing terminal/skip fallback evidence'
    hist=[json.loads(line) for line in (ROOT/'STATUS_HISTORY.jsonl').read_text().splitlines()]
    assert any(h.get('phase')=='engineering' and len(h.get('active',{}))==16 for h in hist)
    assert all(sum(v['gpu']==g for v in h.get('active',{}).values())<=8 for h in hist for g in (0,1))
    loadjobs={k:j for k,j in engine.items() if j.get('load_gate')};assert len(loadjobs)==16
    for key,j in loadjobs.items():
        ready=read(ROOT/'load_ready'/f'{key}.json');launched=read(ROOT/'launched'/f'{key}.json')
        assert ready['pid']==launched['pid'] and launched['job']==j
    assert validation['engineering_control_steps']==controls and validation['engineering_initialization_steps']==initializations
    assert validation['baseline_full_trajectory_exact'] and validation['stop_saved'] and validation['load_workers']==16
    if experiment=='E049':assert validation['ALT_historical_full_trajectory_exact'] and validation['ALWAYS_full_fallbacks']
    proxy=3*450*max(full_times)/16+2*max(full_times)
    formal_seconds=float(cfg.get('formal_seconds',cfg.get('formal_time_budget_seconds',86400)))
    assert proxy<formal_seconds, 'formal time proxy exceeds actual phase allowance'
    assert storage()+1.5*450*max(full_sizes)<cfg['storage_max_bytes']
    assert shutil.disk_usage(ROOT).free>=cfg['free_reserve_bytes']
    result=dict(updated=now(),formal_allowed=True,passed=True,reviewer_rules_author='independent_review',
        review_kind='automated_evidence_check_from_independently_prefrozen_rules',fresh_human_review=False,
        experiment=experiment,scope='frozen engineering evidence only; no effectiveness selection',
        code_manifest_sha=sha(ROOT/'CODE_MANIFEST.json'),protocol_manifest_sha=sha(ROOT/'PROTOCOL_MANIFEST.json'),
        jobs_sha=sha(ROOT/'JOBS.json'),engineering_validation_sha=sha(ROOT/'ENGINEERING_VALIDATION.json'),
        engineering_exit_sha=sha(ROOT/'ENGINEERING_EXITED.json'),review_rules_sha=sha(Path(__file__)),
        checked_engineering_receipts=len(engine),engineering_control_steps=controls,engineering_initialization_steps=initializations,
        original_baseline_exact=True,historical_control_exact=True,three_checkpoint_schedule_checked=True,
        selected_controls_checked=True,candidate_logging_checked=True,formal_time_proxy_seconds=proxy,
        source_evidence_manifest='GATE2_EVIDENCE_MANIFEST.json',scientific_effectiveness_reviewed=False,
        limitations=['Fixed task0 full and task0/task1 short engineering; not all formal trajectories',
                    'Automated evidence check applies pre-reviewed rules; not a future fresh human judgment',
                    'Official already-exposed panel is L2 method validation, not new-task confirmation'])
    write(ROOT/'GATE2_EVIDENCE_MANIFEST.json',evidence_shas);write(ROOT/'GATE2_ACCEPTANCE.json',result)
    print(json.dumps({k:result[k] for k in ['experiment','formal_allowed','checked_engineering_receipts','engineering_control_steps','engineering_initialization_steps','review_kind']}))


if __name__=='__main__':
    main()
