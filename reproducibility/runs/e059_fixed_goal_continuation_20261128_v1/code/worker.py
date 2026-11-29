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
              planned_branch_steps=40, attempt=str(attempt)))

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
        reference = read(ROOT/'REFERENCES.json')[job['source_key']]
        for path, expected in read(ROOT/'SOURCE_MANIFEST.json')[job['source_key']].items():
            assert sha(path) == expected, ('historical source drift', path)
        historical = load(reference['plans'])
        h2 = historical['plans']['H2']
        h2_pool = load(reference['h2_solve'])
        assert h2_pool['branch'] == 'H2_L2' and h2_pool['horizon'] == 2
        checks['original_plan_pool_bound'] = True
        world, policy, cfg, process, metadata = sources.build_world(int(source['seed']), int(source['task']))
        interaction_steps = int(metadata['initialization_steps'])
        raw_input = sources.restore_source(world, policy, source)
        task_goal_info = {k: cpu(v) for k,v in raw_input.items() if k == 'goal' or k.startswith('goal_')}
        checks['source_observation_restored'] = digest(raw_input) == digest(world.infos)
        initial_context = sources.capture_context(world, policy)
        save(attempt/'source_context.pt', initial_context)
        progress('loaded')
        probe = Probe(policy, attempt, progress)
        probe.step = step0
        prepared = policy._prepare_info(copy.deepcopy(raw_input))
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            probe.branch = 'source_native'
            policy.solver.solve(copy.deepcopy(prepared), steps_taken=step0, eval_budget=350)
            native = dict(probe.entries)
            differences = {}
            for level, path in source['native_solves'].items():
                previous = load(path)
                current = native[int(level)]
                differences[level] = dict(actions=maxdiff(current['output']['actions'],previous['output']['actions']),
                    predictions=maxdiff(current['output']['predictions']['predicted_embed_0'],previous['output']['predictions']['predicted_embed_0']),
                    initial=maxdiff(current['initial'],previous['initial']))
                assert current['record']['n_iters'] == previous['record']['n_iters']
                assert torch.equal(current['final_costs'].argmin(1),previous['final_costs'].argmin(1))
            checks['native_archive_diffs'] = differences
            assert max(v for item in differences.values() for v in item.values()) <= 1e-5
            checks['native_archive_identity'] = True
            g3 = historical['g3']
            assert torch.equal(native[2]['input']['goal_embed_0'],g3)
            checks['original_g3_identity'] = True
            with torch.no_grad():
                start_embeddings=policy.solver._encode_all_levels(info_dict=prepared,key='pixels')
                features['start_distance_to_original_g3']=float((start_embeddings['embed_3']-g3.to(policy.solver.level_solvers[2].device)).square().mean())
            native_post = sources.capture_context(world,policy)
            assert digest(native_post['buffers']) == digest(initial_context['buffers'])
            sources.restore_context(world,policy,native_post)
            # Saved normalized L1 output goes through the unchanged controller postprocess.
            first = execute(h2['output'], step0, 'H2_first')
            previous_first = load(reference['first'])
            checks['prefix_actions_maxdiff'] = maxdiff(np.asarray(first['actions']),np.asarray(previous_first['actions']))
            checks['prefix_states_maxdiff'] = maxdiff(np.asarray(first['states']),np.asarray(previous_first['states']))
            checks['prefix_observations_equal'] = first['observation_hashes'] == previous_first['observation_hashes']
            assert checks['prefix_actions_maxdiff'] == 0 and checks['prefix_states_maxdiff'] <= 1e-10
            assert checks['prefix_observations_equal']
            d0 = read(reference['receipt'])['branches']['H2R']['distance_start']
            d10 = distance(first['success'])
            assert abs(d10-read(reference['receipt'])['branches']['H2R']['distance10']) <= 1e-10
            if first['success']:
                for name in ('H2T','H2F','H2R'):
                    branches[name] = summarize(first,None,d0,d10,d10)
                checks['prefix_absorbed'] = True
            else:
                midpoint = sources.capture_context(world,policy)
                save(attempt/'midpoint_context.pt',midpoint)
                probe.branch = 'midpoint_native_refresh';probe.step = step0+10
                r_output = policy.solver.solve(copy.deepcopy(current_info()),steps_taken=step0+10,eval_budget=350)
                refresh = dict(probe.entries)
                common = sources.capture_context(world,policy)
                save(attempt/'common_context.pt',common)
                with torch.no_grad():
                    midpoint_embeddings=policy.solver._encode_all_levels(info_dict=current_info(),key='pixels')
                    features['midpoint_distance_to_original_g3']=float((midpoint_embeddings['embed_3']-g3.to(policy.solver.level_solvers[2].device)).square().mean())
                checks['refresh_physical_unchanged'] = digest(midpoint['environment']) == digest(common['environment'])
                assert checks['refresh_physical_unchanged']
                s1,s2 = (policy.solver.level_solvers[l] for l in (1,2))
                warm = h2_pool['final'][:,:,1:2].clone()
                winner = int(h2_pool['final_costs'][0].argmin())
                assert torch.equal(warm[:,winner],h2['mid']['actions'][:,1:2])
                checks['warm_contains_original_winner'] = True
                save(attempt/'REQUESTS.pt',dict(g3=g3,original_request=h2['mid'],F_initial=warm,
                    refreshed_L2_input=refresh[2]['input'],L1_initial=refresh[1]['initial'],
                    common_context_digest=digest(common),nominal_deadline=step0+20))

                def solve_tail(name):
                    sources.restore_context(world,policy,common)
                    assert digest(sources.capture_context(world,policy)) == digest(common)
                    low = copy.deepcopy(refresh[1]['input'])
                    if name == 'H2F':
                        upper = copy.deepcopy(refresh[2]['input'])
                        upper.update(goal_embed_0=cpu(g3),goal_embed_0_level=3,
                            goal_embed_0_in_upper_space=True,dense_upper_goal_projection=True)
                        probe.branch='H2F_L2';probe.step=step0+10
                        probe.forced_initial[2] = warm
                        mid = s2.solve(upper,planning_horizon=1,steps_taken=step0+10,eval_budget=350)
                        entry=probe.entries[2]
                        assert torch.equal(entry['initial'],warm)
                        assert torch.equal(entry['input']['goal_embed_0'],g3)
                        assert entry['record']['horizon'] == 1
                        assert entry['_optimizer'].state_dict()['param_groups'][0]['lr'] == 0.1
                        assert max(int(state['step']) for state in entry['_optimizer'].state_dict()['state'].values()) == entry['record']['n_iters'][0]
                        low.update(goal_embed_0=cpu(mid['predictions']['predicted_embed_0'][:,1:2]),
                            goal_action=cpu(mid['actions'][:,:1]))
                        # Restore all L1/global state after extra L2 compute, retaining only its request.
                        sources.restore_context(world,policy,common)
                        checks['F_warm_goal_horizon_and_fresh_optimizer'] = True
                    else:
                        assert name == 'H2T'
                        low.update(goal_embed_0=cpu(h2['mid']['predictions']['predicted_embed_0'][:,2:3]),
                            goal_action=cpu(h2['mid']['actions'][:,1:2]))
                    low.update(goal_embed_0_in_upper_space=True,goal_embed_0_level=2,
                        dense_upper_goal_projection=False)
                    probe.branch=name+'_L1';probe.step=step0+10
                    probe.forced_initial[1]=refresh[1]['initial']
                    output=s1.solve(low,planning_horizon=2,steps_taken=step0+10,eval_budget=350)
                    assert torch.equal(probe.entries[1]['initial'],refresh[1]['initial'])
                    assert digest(sources._buffers(policy)) == digest(common['buffers'])
                    save(attempt/(name+'_REQUEST.pt'),dict(input=low,output=output))
                    return output

                t_output=solve_tail('H2T')
                f_output=solve_tail('H2F')
                outputs={'H2R':r_output,'H2T':t_output,'H2F':f_output}
                for name in ('H2R','H2T','H2F'):
                    sources.restore_context(world,policy,common)
                    assert digest(sources.capture_context(world,policy)) == digest(common)
                    tail=execute(outputs[name],step0+10,name+'_tail')
                    branches[name]=summarize(first,tail,d0,d10,distance(tail['success']))
                    if name != 'H2F':
                        previous=load(reference['R_tail' if name=='H2R' else 'T_tail'])
                        checks[name+'_actions_maxdiff']=maxdiff(np.asarray(tail['actions']),np.asarray(previous['actions']))
                        checks[name+'_states_maxdiff']=maxdiff(np.asarray(tail['states']),np.asarray(previous['states']))
                        checks[name+'_observations_equal']=tail['observation_hashes']==previous['observation_hashes']
                        assert checks[name+'_actions_maxdiff']==0 and checks[name+'_states_maxdiff']<=1e-10
                        assert checks[name+'_observations_equal']
                    with torch.no_grad():
                        end=policy._prepare_info(copy.deepcopy(world.infos))
                        embeddings=policy.solver._encode_all_levels(info_dict=end,key='pixels')
                        features[name+'_final_distance_to_original_g3']=float((embeddings['embed_3']-g3.to(s2.device)).square().mean())
                features['macro_T_F_mse']=float((load(attempt/'H2F_REQUEST.pt')['input']['goal_action']-h2['mid']['actions'][:,1:2]).square().mean())
                features['request_T_F_mse']=float((load(attempt/'H2F_REQUEST.pt')['input']['goal_embed_0']-h2['mid']['predictions']['predicted_embed_0'][:,2:3]).square().mean())
                checks['all_L1_initial_paired']=True
                checks['all_branch_contexts_isolated']=True
                if job.get('repeat'):
                    # Reverse F/T solve order; each starts from the same saved context.
                    for name in ('H2F','H2T'):
                        repeated_output=solve_tail(name)
                        checks[name+'_repeat_plan_maxdiff']=maxdiff(repeated_output['actions'],outputs[name]['actions'])
                        checks[name+'_repeat_prediction_maxdiff']=maxdiff(repeated_output['predictions']['predicted_embed_0'],outputs[name]['predictions']['predicted_embed_0'])
                        assert checks[name+'_repeat_plan_maxdiff']<=1e-5
                        assert checks[name+'_repeat_prediction_maxdiff']<=1e-5
                        sources.restore_context(world,policy,common)
                        repeated=execute(repeated_output,step0+10,name+'_repeat_tail')
                        original=load(attempt/'trajectories'/(name+'_tail.pt'))
                        checks[name+'_repeat_actions_maxdiff']=maxdiff(np.asarray(repeated['actions']),np.asarray(original['actions']))
                        checks[name+'_repeat_states_maxdiff']=maxdiff(np.asarray(repeated['states']),np.asarray(original['states']))
                        checks[name+'_repeat_observations_equal']=repeated['observation_hashes']==original['observation_hashes']
                        assert checks[name+'_repeat_actions_maxdiff']==0 and checks[name+'_repeat_states_maxdiff']<=1e-10
                        assert checks[name+'_repeat_observations_equal']
            checks['h2_shared_prefix']=len({b['first_trajectory_hash'] for b in branches.values()})==1
            assert checks['h2_shared_prefix'] and set(branches)=={'H2T','H2F','H2R'}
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
