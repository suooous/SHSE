"""Finite, one-source, paired horizon/continuation experiment. Import starts nothing."""
import copy
import os
import signal
import sys
import time
import traceback
from collections import deque
from pathlib import Path

from io_utils import ROOT, cpu, digest, load, now, read, save, settings, sha, verify, write


def maxdiff(a, b):
    import numpy as np
    import torch
    if torch.is_tensor(a): a = a.detach().cpu().numpy()
    if torch.is_tensor(b): b = b.detach().cpu().numpy()
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a-b))) if a.size else 0.


def main():
    verify()
    import numpy as np
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    settings()
    from io_utils import runtime_imports
    runtime_imports()
    import physics
    import sources
    from optimizer_probe import Probe, expanded_cost

    key = sys.argv[1]
    job = read(ROOT/'JOBS.json')[key]
    source_path = ROOT/'SOURCES.json'
    if not source_path.exists(): source_path = ROOT/'sources.json'
    source = read(source_path)[job['source_key']]
    step0 = int(source.get('source_step', source['step']))
    attempt = ROOT/'attempts'/key/str(time.time_ns())
    attempt.mkdir(parents=True)
    world = policy = None
    interaction_steps = 0
    branches = {}
    checks = {}
    features = {}
    branch_name = 'loading'
    absolute_step = step0
    error = None
    complete = False
    started = time.monotonic()
    probe = None
    metadata = {}
    task_goal_info = {}
    cap = int(job['interaction_steps_cap'])

    def guard():
        if (ROOT/'STOP').exists(): raise InterruptedError('STOP')
        cfg = read(ROOT/'CONFIG.json')
        deadline = cfg.get('deadline_epoch')
        if deadline is not None and time.time() > deadline: raise TimeoutError('experiment deadline')
        if interaction_steps > cap: raise RuntimeError('job interaction cap exceeded')

    def progress(phase='running'):
        guard()
        write(ROOT/'progress'/f'{key}.json', dict(updated=now(), pid=os.getpid(), phase=phase,
              source_key=job['source_key'], branch=branch_name, physical_step=absolute_step,
              interaction_steps=interaction_steps, initialization_steps=metadata.get('initialization_steps', 0),
              planned_branch_steps=70 if job.get('plus') else 50, attempt=str(attempt)))

    def stop(signum, frame): raise InterruptedError(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def current_info():
        world.infos.update(copy.deepcopy(task_goal_info))
        return policy._prepare_info(copy.deepcopy(world.infos))

    def primitive_plan(output):
        actions = output['actions']
        keep = min(int(policy.cfg.receding_horizon), actions.shape[1])
        return actions[:,:keep].reshape(1, keep*policy.execution_plan_config.action_block, -1)

    def execute(output, start, label, prior_trace=None):
        nonlocal interaction_steps, branch_name, absolute_step
        branch_name = label
        absolute_step = start
        policy._steps_taken = start
        policy._action_buffer = deque(primitive_plan(output).transpose(0,1),
                                      maxlen=policy.flatten_receding_horizon)
        assert len(policy._action_buffer) == 10
        trace = dict(states=[physics.raw_state(world)[0]], actions=[], flags=[],
                     initial_observation=cpu(world.infos),
                     xy=[world.envs.unwrapped.envs[0].unwrapped.data.qpos[:2].copy()],
                     observation_hashes=[digest(world.infos)], actual_steps=0, success=False)
        raw = world.envs.unwrapped.envs[0].unwrapped
        # Record the exact controls sent to the simulator, retaining original postprocessing.
        original_get = policy.get_action
        def observed_get(info, **kwargs):
            value = original_get(info, **kwargs)
            trace['actions'].append(np.asarray(value).copy())
            return value
        policy.get_action = observed_get
        try:
            for physical_index in range(10):
                guard()
                if interaction_steps >= cap: raise RuntimeError('job interaction cap before step')
                world.infos.update(copy.deepcopy(task_goal_info))
                world.step()
                world.infos.update(copy.deepcopy(task_goal_info))
                world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
                interaction_steps += 1
                absolute_step += 1
                trace['actual_steps'] += 1
                trace['states'].append(physics.raw_state(world)[0])
                trace['xy'].append(raw.data.qpos[:2].copy())
                trace['observation_hashes'].append(digest(world.infos))
                success = bool(world.terminateds[0])
                truncated = bool(world.truncateds[0])
                trace['flags'].append([success, truncated])
                if truncated and not success: raise RuntimeError('non-success truncation during short branch')
                trace['success'] = success
                progress()
                if job.get('stop_gate') and interaction_steps >= int(job.get('stop_at_interactions', 6)):
                    raise InterruptedError('prespecified STOP partial gate')
                if success: break
        finally:
            policy.get_action = original_get
            trace['final_observation'] = cpu(world.infos)
            trace['final_environment'] = physics.env_capture(world)
            save(attempt/'trajectories'/f'{label}.pt', trace)
        return trace

    def distance(success=False):
        return float(sources.path_distance(world, success=success))

    def summarize(first, tail, d0, d10, d20):
        success = first['success'] or (tail is not None and tail['success'])
        return dict(distance_start=d0, distance10=d10, distance20=d20,
                    progress10=d0-d10, progress20=d0-d20,
                    diagnostic_success=success, success_absorbed=success,
                    physical_steps=first['actual_steps']+(tail['actual_steps'] if tail else 0),
                    first_trajectory_hash=digest(first), tail_trajectory_hash=digest(tail) if tail else None)

    try:
        world, policy, cfg, process, metadata = sources.build_world(int(source['seed']), int(source['task']))
        interaction_steps = int(metadata.get('initialization_steps', 5))
        raw_input = sources.restore_source(world, policy, source)
        task_goal_info = {k: cpu(v) for k,v in raw_input.items() if k == 'goal' or k.startswith('goal_')}
        initial_context = sources.capture_context(world, policy)
        checks['source_observation_restored'] = digest(raw_input) == digest(world.infos)
        save(attempt/'source_context.pt', initial_context)
        progress('loaded')
        if job.get('load_gate'):
            barrier_started = time.monotonic()
            while not (ROOT/'LOAD_RELEASE').exists():
                guard()
                if time.monotonic()-barrier_started > 1200: raise TimeoutError('load barrier timeout')
                progress('loaded')
                time.sleep(1)
        probe = Probe(policy, attempt, progress)
        probe.step = step0
        prepared = policy._prepare_info(copy.deepcopy(raw_input))
        save(attempt/'prepared_source.pt', prepared)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            probe.branch = 'source_native'
            native_output = policy.solver.solve(copy.deepcopy(prepared), steps_taken=step0, eval_budget=350)
            native_entries = dict(probe.entries)
            assert set(native_entries) == {1,2,3}
            assert native_entries[2]['horizon'] == native_entries[1]['horizon'] == 2
            assert native_entries[3]['horizon'] > 1
            g3 = native_entries[2]['input']['goal_embed_0']
            upper = native_entries[3]['output']['predictions']['predicted_embed_0']
            assert torch.equal(g3, upper[:,1:2]) and upper.shape[1] > 2
            checks['native_generated_goal'] = True
            native_diffs = {}
            for level, archived in source.get('native_solves', {}).items():
                previous = load(archived)
                entry = native_entries[int(level)]
                previous_output = previous.get('output', previous)
                native_diffs[level] = dict(
                    actions=maxdiff(entry['output']['actions'], previous_output['actions']),
                    predictions=maxdiff(entry['output']['predictions']['predicted_embed_0'],
                                        previous_output['predictions']['predicted_embed_0']),
                    initial=maxdiff(entry['initial'],previous['initial']))
            checks['native_archive_diffs'] = native_diffs
            checks['native_archive_iters_equal'] = all(
                native_entries[int(level)]['record']['n_iters'] == load(path)['record']['n_iters']
                for level,path in source.get('native_solves',{}).items())
            checks['native_archive_slots_equal'] = all(
                torch.equal(native_entries[int(level)]['final_costs'].argmin(dim=1),
                            load(path)['final_costs'].argmin(dim=1))
                for level,path in source.get('native_solves',{}).items())
            if job['phase'] == 'engineering':
                assert native_diffs and max(v for d in native_diffs.values() for v in d.values()) <= 1e-5, native_diffs
                assert checks['native_archive_iters_equal'] and checks['native_archive_slots_equal']
            native_post = sources.capture_context(world, policy)
            native_state_hash = digest(native_post)
            checks['native_buffers_unchanged'] = digest(native_post['buffers']) == digest(initial_context['buffers'])
            assert checks['native_buffers_unchanged'], 'native solve changed checkpoint queues/buffers'
            s2 = policy.solver.level_solvers[2]
            s1 = policy.solver.level_solvers[1]
            upper_info = copy.deepcopy(native_entries[2]['input'])
            upper_info.update(dense_upper_goal_projection=True, goal_embed_0_level=3,
                              goal_embed_0_in_upper_space=True)
            low_info = copy.deepcopy(native_entries[1]['input'])
            plans = {}
            plan_entries = {}
            low_entries = {}
            for name, horizon in [('H1',1),('H2',2)]:
                sources.restore_context(world, policy, native_post)
                probe.branch = name+'_L2'
                probe.step = step0
                if name == 'H2':
                    # Slot zero is the queue prior mean; all nonzero slots get independent tail noise.
                    prior_mean, prior_std = s2._get_action_prior_stats()
                    gen = torch.Generator(device=s2.device).manual_seed(
                        46000000 + int(source['seed'])*10000 + int(source['task'])*100 + step0)
                    first = plan_entries['H1']['initial'].to(s2.device)
                    second = prior_mean.view(1,1,1,-1).expand(1,s2.num_samples,1,-1).clone()
                    second[:,1:] += torch.randn(second[:,1:].shape, generator=gen, device=s2.device) * (prior_std*s2.var_scale).view(1,1,1,-1)
                    probe.forced_initial[2] = torch.cat([first,second], dim=2)
                mid = s2.solve(copy.deepcopy(upper_info), planning_horizon=horizon,
                               steps_taken=step0, eval_budget=350)
                plan_entries[name] = probe.entries[2]
                info1 = copy.deepcopy(low_info)
                info1.update(goal_embed_0=cpu(mid['predictions']['predicted_embed_0'][:,1:2]),
                             goal_action=cpu(mid['actions'][:,:1]), goal_embed_0_in_upper_space=True,
                             goal_embed_0_level=2, dense_upper_goal_projection=False)
                probe.branch = name+'_L1'
                output = s1.solve(info1, planning_horizon=2, steps_taken=step0, eval_budget=350)
                low_entries[name] = probe.entries[1]
                plans[name] = dict(mid=mid, output=output)
                if name == 'H1' and job['phase'] == 'engineering' and source.get('n1_solves'):
                    reference_diffs = {}
                    for level, path in source['n1_solves'].items():
                        previous = load(path)
                        entry = plan_entries['H1'] if int(level) == 2 else low_entries['H1']
                        reference_diffs[level] = dict(
                            actions=maxdiff(entry['output']['actions'],previous['output']['actions']),
                            predictions=maxdiff(entry['output']['predictions']['predicted_embed_0'],
                                                previous['output']['predictions']['predicted_embed_0']),
                            initial=maxdiff(entry['initial'],previous['initial']))
                    checks['archived_N1_diffs'] = reference_diffs
                    checks['archived_N1_iters_equal'] = all(
                        (plan_entries['H1'] if int(level)==2 else low_entries['H1'])['record']['n_iters'] == load(path)['record']['n_iters']
                        for level,path in source['n1_solves'].items())
                    checks['archived_N1_slots_equal'] = all(
                        torch.equal((plan_entries['H1'] if int(level)==2 else low_entries['H1'])['final_costs'].argmin(dim=1),
                                    load(path)['final_costs'].argmin(dim=1))
                        for level,path in source['n1_solves'].items())
                    checks['archived_N1_reproduced'] = max(v for d in reference_diffs.values() for v in d.values()) <= 1e-5
                    assert checks['archived_N1_reproduced'] and checks['archived_N1_iters_equal'] and checks['archived_N1_slots_equal'], reference_diffs
            checks['paired_initial'] = torch.equal(plan_entries['H1']['initial'], plan_entries['H2']['initial'][:,:,:1])
            assert checks['paired_initial']
            checks['dense'] = all(e['input']['dense_upper_goal_projection'] for e in plan_entries.values())
            checks['first_only'] = all(v['output']['actions'].shape[1] == 2 for v in plans.values())
            # All side solves begin from native post-state, so L1 RNG is paired independently of horizon shape.
            checks['same_L1_initial'] = torch.equal(low_entries['H1']['initial'],low_entries['H2']['initial'])
            assert checks['same_L1_initial']
            h1_action = plans['H1']['mid']['actions'][:,None]
            h2_action = plans['H2']['mid']['actions'][:,None]
            c1,_ = expanded_cost(s2, upper_info, h1_action)
            c2first,_ = expanded_cost(s2, upper_info, h2_action[:,:,:1])
            c2last,_ = expanded_cost(s2, upper_info, h2_action)
            with torch.no_grad():
                projected_current,_ = s2.model._project_to_goal_space(
                    upper_info['embed_0'].to(s2.device)[:,None],None,
                    use_upper_space=True,dense=True,goal_level=3)
                current_goal_distance = float((projected_current[:,0]-g3.to(s2.device)).square().mean())
            features.update(S=float(c2first.item()-c1.item()), G=float(c2first.item()-c2last.item()),
                            H1_first_cost=float(c1.item()), H2_first_cost=float(c2first.item()),
                            H2_terminal_cost=float(c2last.item()),
                            target_distance=current_goal_distance,
                            first_action_disagreement=float((h1_action-h2_action[:,:,:1]).square().mean()))
            if job['phase'] == 'engineering':
                ordinary,grad0 = expanded_cost(s2, upper_info, plan_entries['H2']['initial'], dense=False, gradient=True)
                dense,grad1 = expanded_cost(s2, upper_info, plan_entries['H2']['initial'], dense=True, gradient=True)
                checks['dense_ordinary_cost_maxdiff'] = maxdiff(ordinary,dense)
                checks['dense_ordinary_gradient_maxdiff'] = maxdiff(grad0,grad1)
                assert checks['dense_ordinary_cost_maxdiff'] <= 1e-5
                assert bool(torch.isfinite(grad0).all() and torch.isfinite(grad1).all())
                checks['dense_ordinary_numerical_equivalence_passed'] = (
                    checks['dense_ordinary_cost_maxdiff'] <= 1e-5 and
                    checks['dense_ordinary_gradient_maxdiff'] <= 1e-5)
                checks['historical_N2_numerical_substitution_allowed'] = checks['dense_ordinary_numerical_equivalence_passed']
                checks['H2_first_gradient_norm'] = float(grad1[:,:,:1].norm())
                checks['H2_second_gradient_norm'] = float(grad1[:,:,1:].norm())
                assert checks['H2_first_gradient_norm'] > 0 and checks['H2_second_gradient_norm'] > 0
                sources.restore_context(world,policy,native_post)
                probe.branch='H2_ordinary_equivalence'
                probe.forced_initial[2]=plan_entries['H2']['initial']
                ordinary_info=copy.deepcopy(upper_info)
                ordinary_info['dense_upper_goal_projection']=False
                ordinary_output=s2.solve(ordinary_info,planning_horizon=2,steps_taken=step0,eval_budget=350)
                checks['dense_ordinary_optimized_actions_maxdiff']=maxdiff(ordinary_output['actions'],plans['H2']['mid']['actions'])
                checks['dense_ordinary_optimized_predictions_maxdiff']=maxdiff(
                    ordinary_output['predictions']['predicted_embed_0'],plans['H2']['mid']['predictions']['predicted_embed_0'])
                checks['dense_ordinary_optimized_fullpool_maxdiff']=maxdiff(probe.entries[2]['final'],plan_entries['H2']['final'])
            plus_trace = None
            if job.get('plus'):
                sources.restore_context(world, policy, native_post)
                probe.branch = 'H2PLUS_optimizer'
                midplus, plus_trace = probe.continuation(plan_entries['H2'],90)
                checks['plus_extra_updates'] = plus_trace['extra_updates']
                info1 = copy.deepcopy(low_info)
                info1.update(goal_embed_0=cpu(midplus['predictions']['predicted_embed_0'][:,1:2]),
                             goal_action=cpu(midplus['actions'][:,:1]), goal_embed_0_in_upper_space=True,
                             goal_embed_0_level=2, dense_upper_goal_projection=False)
                probe.branch='H2PLUS_L1'
                plans['H2PLUS'] = dict(mid=midplus,output=s1.solve(info1,planning_horizon=2,steps_taken=step0,eval_budget=350))
            sources.restore_context(world, policy, native_post)
            checks['side_restored'] = digest(sources.capture_context(world,policy)) == native_state_hash
            assert checks['side_restored']
            save(attempt/'PLANS.pt',dict(plans=plans,features=features,g3=g3,native_entries={
                l:{k:v for k,v in e.items() if not k.startswith('_')} for l,e in native_entries.items()}))
            initial_distance = distance()
            for name in ('H1','H2','H2PLUS'):
                if name not in plans: continue
                sources.restore_context(world,policy,native_post)
                first = execute(plans[name]['output'],step0,name+'_first')
                d10 = distance(first['success'])
                if first['success']:
                    result=summarize(first,None,initial_distance,d10,d10)
                    branches[name+'R' if name!='H2PLUS' else 'H2PLUS_R']=result
                    if name=='H2': branches['H2T']=copy.deepcopy(result)
                    continue
                after_first = sources.capture_context(world,policy)
                probe.branch = name+'_R_native'
                probe.step = step0+10
                fresh_info = current_info()
                refresh_output = policy.solver.solve(copy.deepcopy(fresh_info),steps_taken=step0+10,eval_budget=350)
                refresh_low_entry = probe.entries[1]
                refresh_post = sources.capture_context(world,policy)
                tail = execute(refresh_output,step0+10,name+'_R_tail')
                branches[name+'R' if name!='H2PLUS' else 'H2PLUS_R'] = summarize(first,tail,initial_distance,d10,distance(tail['success']))
                if name=='H2':
                    # T receives the same native refresh compute/state advance before the alternative L1 solve.
                    sources.restore_context(world,policy,refresh_post)
                    current_low = copy.deepcopy(refresh_low_entry['input'])
                    current_low.update(goal_embed_0=cpu(plans['H2']['mid']['predictions']['predicted_embed_0'][:,2:3]),
                                       goal_action=cpu(plans['H2']['mid']['actions'][:,1:2]),
                                       goal_embed_0_in_upper_space=True,goal_embed_0_level=2,
                                       dense_upper_goal_projection=False)
                    probe.branch='H2_T_L1';probe.step=step0+10
                    probe.forced_initial[1]=refresh_low_entry['initial']
                    t_output = s1.solve(current_low,planning_horizon=2,steps_taken=step0+10,eval_budget=350)
                    checks['tail_L1_initial_paired'] = torch.equal(probe.entries[1]['initial'],refresh_low_entry['initial'])
                    assert checks['tail_L1_initial_paired']
                    checks['tail_original_request'] = torch.equal(current_low['goal_embed_0'],plans['H2']['mid']['predictions']['predicted_embed_0'][:,2:3])
                    sources.restore_context(world,policy,refresh_post)
                    tail_t=execute(t_output,step0+10,'H2_T_tail')
                    branches['H2T']=summarize(first,tail_t,initial_distance,d10,distance(tail_t['success']))
                    checks['h2_shared_prefix'] = branches['H2T']['first_trajectory_hash']==branches['H2R']['first_trajectory_hash']
                    assert checks['h2_shared_prefix']
            if job.get('repeat'):
                sources.restore_context(world,policy,native_post)
                repeated=execute(plans['H1']['output'],step0,'H1_repeat')
                first_h1=load(attempt/'trajectories/H1_first.pt')
                checks['repeated_actions_maxdiff']=maxdiff(np.asarray(repeated['actions']),np.asarray(first_h1['actions']))
                checks['repeated_states_maxdiff']=maxdiff(np.asarray(repeated['states']),np.asarray(first_h1['states']))
                checks['repeated_observation_hashes_equal']=repeated['observation_hashes']==first_h1['observation_hashes']
                assert checks['repeated_actions_maxdiff']==0 and checks['repeated_states_maxdiff']<=1e-10
                assert checks['repeated_observation_hashes_equal']
            complete=True
    except BaseException as exc:
        error=repr(exc)
        traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        if probe is not None: save(attempt/'COMPUTE.pt',probe.calls)
        row=dict(updated=now(),complete=complete,error=error,job=job,source_key=job['source_key'],
                 seed=source['seed'],task=source['task'],source_step=step0,attempt=str(attempt),
                 initialization_steps=metadata.get('initialization_steps',0), interaction_steps=interaction_steps,
                 branches=branches,features=features,checks=checks,metadata=metadata,
                 source_witness_sha256=source['witness_sha256'],seconds=time.monotonic()-started)
        write(attempt/'result.json',row)
        write(ROOT/('done' if complete else 'errors')/f'{key}.json',row)
        if world is not None:
            try:
                from bank import close
                close(world)
            except BaseException:
                traceback.print_exc()
    if not complete: raise RuntimeError(error)


if __name__=='__main__':
    main()
