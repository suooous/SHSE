"""Offline measurement and fixed-deadline execution branches for phase one."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend, sdpa_kernel

from subgoal_phase1 import (ROOT, REPO, support, cpu, save_json, save_torch,
                            configure, build_policy, fake_env, pe, swm, metadata)


def mse(a, b):
    return float((torch.as_tensor(a).float().cpu() - torch.as_tensor(b).float().cpu()).square().mean())


def encode(p, info):
    prepared = p._prepare_info(cpu(info))
    return {int(k.split('_')[-1]): v.cpu() for k, v in p.solver._encode_all_levels(prepared).items()}


def projected(p, level, entry):
    s = p.solver.level_solvers[level]
    info = entry['input']
    pred = entry['output']['predictions']['predicted_embed_0'].cuda().unsqueeze(1)
    with torch.no_grad():
        z, _ = s.model._project_to_goal_space(pred, None,
            use_upper_space=info.get('goal_embed_0_in_upper_space', False),
            dense=info.get('dense_upper_goal_projection', False),
            goal_level=info.get('goal_embed_0_level', level + 1))
    return z[:, 0].cpu()


def classify(entries, level, goal_encoded):
    e = entries.get(level)
    upper = entries.get(level + 1)
    if e is None or not e['input'].get('goal_embed_0_in_upper_space', False) or upper is None:
        return 'interface_skipped'
    target = e['input']['goal_embed_0']
    native = upper['output']['predictions']['predicted_embed_0'][:, 1:2]
    if torch.equal(target, native):
        return 'generated'
    if torch.equal(target, goal_encoded[level + 1]):
        return 'replaced_by_task_goal'
    return 'other_target'


def analyze_episode(cfg, model, path):
    out = path.with_name(path.stem.replace('_trace', '_measure') + '.json')
    if out.exists():
        return
    tr = torch.load(path, weights_only=False)
    p = build_policy(cfg, model, fake_env())
    # Window size 1 makes endpoint encoding the exact representation of real
    # observations at each sampled stride. Assert rather than silently assume.
    assert all(m.temporal_window_size == 1 for m in model.jepas)
    budget = len(tr['actions'])
    base = tr['inputs'][0]
    with torch.no_grad():
        real = {}
        for t in sorted(set([x['env_step'] for x in tr['plans']] + list(range(0, budget+1, 10)))):
            info = cpu(tr['inputs'][min(t, budget-1)])
            info['pixels'] = tr['pixels'][t]
            real[t] = encode(p, info)
        prepared = p._prepare_info(cpu(base))
        goal = {int(k.split('_')[-1]): v.cpu() for k, v in p.solver._encode_all_levels(prepared, key='goal').items()}
        rows = []
        steps = sorted(set(x['env_step'] for x in tr['plans']))
        for step in steps:
            entries = {x['level']: x for x in tr['plans'] if x['env_step'] == step}
            for level in (1, 2):
                source = classify(entries, level, goal)
                if source == 'interface_skipped':
                    rows.append({'step': step, 'interface': f'L{level+1}->L{level}', 'source': source})
                    continue
                e = entries[level]
                z = projected(p, level, e)
                deadline = 10 if level == 1 else 20
                target = e['input']['goal_embed_0'][:, -1:]
                pred = z[:, 1:2]
                # Standard stage has exactly one projected future endpoint.
                row = {'step': step, 'interface': f'L{level+1}->L{level}', 'source': source,
                       'deadline_steps': deadline, 'target_step': step+deadline,
                       'horizon': e['compute']['horizon'], 'projected_frames': z.shape[1],
                       'start_mse': mse(real[step][level+1], target),
                       'predicted_mse': mse(pred, target),
                       'compute': e['compute'],
                       'task_already_succeeded': bool(tr['done'][:step, 0].any()),
                       'crosses_termination': bool(tr['done'][step:min(step+deadline,budget)].any()),
                       'insufficient_budget': step+deadline > budget}
                if level == 1 and step+deadline <= budget:
                    actual = real[step+deadline][2]
                    row.update(actual_mse=mse(actual, target), model_reality_mse=mse(actual, pred),
                               displacement_xy=float(np.linalg.norm(tr['states'][step+deadline,:2]-tr['states'][step,:2])),
                               height=float(tr['states'][step+deadline,2]))
                    row['actual_start_ratio'] = row['actual_mse'] / max(row['start_mse'], 1e-12)
                row['predicted_start_ratio'] = row['predicted_mse'] / max(row['start_mse'], 1e-12)
                rows.append(row)
    save_json(out, {'episode': path.parent.name, 'task': int(path.name.split('_')[1]), 'rows': rows})
    save_torch(out.with_suffix('.pt'), {'real_embeddings': real, 'goal_embeddings': goal})
    print('MEASURE_COMPLETE', path, len(rows), flush=True)


def make_world(cfg, model, saved):
    p = build_policy(cfg, model)
    world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(64,64), verbose=0)
    world.set_policy(p)
    world.reset(seed=42)
    restore(world, p, saved)
    return world, p


def restore(world, p, saved):
    support.env_restore(world, saved['environment'])
    world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
    world.terminateds = np.zeros(1, dtype=bool)
    world.truncateds = np.zeros(1, dtype=bool)
    support.rng_restore(p, saved['rng'])
    p.reset()
    assert np.array_equal(support.raw_state(world)[0], saved['environment']['integration'])


def execute(world, actions):
    states, full, infos, done = [], [], [], []
    goals = {k: cpu(v) for k, v in world.infos.items() if k.startswith('goal')}
    for action in actions:
        ob, rew, term, trunc, info = world.envs.step(np.asarray(action).reshape(1,8))
        world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
        world.infos = info
        world.infos.update(cpu(goals))
        s, q = support.raw_state(world)
        full.append(s); states.append(q); infos.append(cpu(world.infos)); done.append(np.r_[term,trunc])
    return {'states': np.stack(states), 'integration': np.stack(full), 'infos': infos, 'done': np.stack(done),
            'actions': np.asarray(actions)}


def action_env(p, actions):
    a = actions.detach().cpu().numpy().reshape(-1,8)
    return p.process['action'].inverse_transform(a)


def info_for(p, raw_info, level, target, goal_level):
    info = p._prepare_info(cpu(raw_info))
    encoded = p.solver._encode_all_levels(info)
    info.update(embed_0=encoded[f'embed_{level}'], goal_embed_0=target.clone(),
                goal_embed_0_in_upper_space=True, goal_embed_0_level=goal_level,
                dense_upper_goal_projection=False, action_cost_weight=0.0)
    return info


def solve_low(p, raw_info, level, target, horizon, goal_level):
    s = p.solver.level_solvers[level]
    info = info_for(p, raw_info, level, target, goal_level)
    # A 10-step remaining L3 deadline contains one L2 transition. With
    # window_size=1, dense projection encodes that endpoint without inventing
    # an extra 10 steps merely to satisfy the original stride-2 grid.
    if level == 2 and horizon == 1:
        info['dense_upper_goal_projection'] = True
    result = s.solve(info_dict=info, planning_horizon=horizon, steps_taken=0, eval_budget=horizon*(5 if level == 1 else 10))
    entry = {'input': cpu(info), 'output': cpu(result), 'compute': copy.deepcopy(s.solve_records[-1])}
    return entry


def direct_prediction(p, raw_info, actions, goal_level, target):
    info = info_for(p, raw_info, 1, target, goal_level)
    norm = p.process['action'].transform(np.asarray(actions).reshape(-1,8))
    blocked = torch.from_numpy(norm).float().reshape(1,-1,40)
    pred = p.solver.level_solvers[1]._rollout_final_actions(info, blocked)
    return projected(p, 1, {'input': info, 'output': {'predictions': pred}})[:, -1:]


def fixed_run(world, p, saved, level, target, feedback):
    restore(world, p, saved)
    start_info = cpu(world.infos)
    all_exec, plans = [], []
    if level == 1:
        entry = solve_low(p, world.infos, 1, target, 2, 2)
        plans.append(entry)
        pred = projected(p, 1, entry)[:, -1:]
        execution = execute(world, action_env(p, entry['output']['actions']))
        all_exec.append(execution)
    else:
        # 20-step L3 target: initial L2 rollout has states at 0,10,20.
        upper = solve_low(p, world.infos, 2, target, 2, 3)
        plans.append(upper)
        pred = projected(p, 2, upper)[:, -1:]
        subgoal = upper['output']['predictions']['predicted_embed_0'][:,1:2]
        lower = solve_low(p, world.infos, 1, subgoal, 2, 2)
        plans.append(lower)
        if feedback:
            all_exec.append(execute(world, action_env(p, lower['output']['actions'])))
            # Exactly 10 steps remain. One L2 action spans that remainder;
            # unlike the original hierarchy, do not skip the fixed L3 goal.
            upper2 = solve_low(p, world.infos, 2, target, 1, 3)
            plans.append(upper2)
            subgoal2 = upper2['output']['predictions']['predicted_embed_0'][:,-1:]
            lower2 = solve_low(p, world.infos, 1, subgoal2, 2, 2)
        else:
            # Decompose second macro step before seeing reality. Use the
            # predicted L1 endpoint as context, and retain the L3 goal.
            synthetic = cpu(start_info)
            low_info = info_for(p, synthetic, 1,
                 upper['output']['predictions']['predicted_embed_0'][:,2:3], 2)
            low_info['embed_0'] = lower['output']['predictions']['predicted_embed_0'][:,-1:].cuda()
            s = p.solver.level_solvers[1]
            result = s.solve(info_dict=low_info, planning_horizon=2, steps_taken=0, eval_budget=10)
            lower2 = {'input': cpu(low_info), 'output': cpu(result), 'compute': copy.deepcopy(s.solve_records[-1])}
            all_exec.append(execute(world, action_env(p, lower['output']['actions'])))
        plans.append(lower2)
        all_exec.append(execute(world, action_env(p, lower2['output']['actions'])))
    actions = np.concatenate([x['actions'] for x in all_exec])
    actual = encode(p, world.infos)[level+1]
    start = encode(p, start_info)[level+1]
    action_prediction = direct_prediction(p, start_info, actions, level+1, target)
    clipped_prediction = direct_prediction(p, start_info, np.clip(actions,-1,1), level+1, target)
    states = np.concatenate([x['states'] for x in all_exec])
    done = np.concatenate([x['done'] for x in all_exec])
    metrics = {'predicted_mse': mse(pred,target), 'actual_mse': mse(actual,target),
               'model_reality_mse': mse(pred,actual),
               'l1_action_prediction_mse': mse(action_prediction,target),
               'l1_action_reality_mse': mse(action_prediction,actual),
               'clipped_action_prediction_mse': mse(clipped_prediction,target),
               'clipped_action_reality_mse': mse(clipped_prediction,actual),
               'action_components_outside_bounds': int(np.count_nonzero(np.abs(actions)>1)),
               'start_mse': mse(start,target), 'steps': len(actions),
               'crosses_termination': bool(done.any()),
               'displacement_xy': float(np.linalg.norm(states[-1,:2]-np.asarray(start_info['xy']).reshape(-1,2)[-1])),
               'height_min': float(states[:,2].min()), 'height_final': float(states[-1,2]),
               'quaternion_final': states[-1,3:7].tolist()}
    metrics['actual_start_ratio'] = metrics['actual_mse']/max(metrics['start_mse'],1e-12)
    metrics['predicted_start_ratio'] = metrics['predicted_mse']/max(metrics['start_mse'],1e-12)
    assert all(np.isfinite(v) for v in metrics.values() if isinstance(v, (int, float)))
    assert len(actions) == (10 if level == 1 else 20)
    return {'metrics': metrics, 'execution': all_exec, 'plans': plans,
            'target': target, 'actual': actual, 'prediction': pred, 'action_prediction': action_prediction}


def branches(cfg, model, tasks):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    out = ROOT / 'branches'
    out.mkdir(exist_ok=True)
    for task in tasks:
        trace = torch.load(ROOT / f'gpu{gpu}_rep0/task_{task:02d}_trace.pt', weights_only=False)
        for step in (0,100):
            stem = f'task_{task:02d}_step_{step:03d}'
            if (out/f'{stem}.json').exists():
                continue
            saved = next(x for x in trace['snapshots'] if x['step']==step)
            entries = {x['level']:x for x in trace['plans'] if x['env_step']==step}
            world,p = make_world(cfg, model, saved)
            rows, detail = [], {}
            try:
                save_json(out / f'{stem}_environment.json', metadata(world,model))
                # Default rendering noise at exactly frozen integration state.
                raw = world.envs.unwrapped.envs[0].unwrapped
                frames, embs = [], []
                for _ in range(12):
                    raw.custom_renderer.update_scene(raw.data, camera=raw.custom_camera)
                    frame = raw.custom_renderer.render().copy()
                    info = cpu(world.infos)
                    info['pixels'] = frame[None,None]
                    frames.append(frame); embs.append(encode(p,info))
                noise = {f'L{i}': {'max_mse': max(mse(embs[0][i], z[i]) for z in embs[1:]),
                                   'mean_mse': float(np.mean([mse(embs[0][i],z[i]) for z in embs[1:]]))}
                         for i in (2,3)}
                noise['max_pixel_delta'] = max(int(np.abs(x.astype(int)-frames[0].astype(int)).max()) for x in frames)
                noise['physical_state_unchanged'] = np.array_equal(support.raw_state(world)[0], saved['environment']['integration'])
                prepared = p._prepare_info(cpu(saved['environment']['infos']))
                goal = {int(k.split('_')[-1]):v.cpu() for k,v in p.solver._encode_all_levels(prepared,key='goal').items()}
                for level in (1,2):
                    source = classify(entries,level,goal)
                    if source != 'generated':
                        rows.append({'level':level,'source':source,'skipped':True})
                        continue
                    target = entries[level]['input']['goal_embed_0']
                    # Match RNG immediately before the original lower solve.
                    branch_saved = cpu(saved)
                    branch_saved['rng']['solvers'][level] = entries[level]['rng_before']
                    high_results=[]
                    for feedback in ([False] if level==1 else [False,True]):
                        for repeat in (0,1):
                            key=f'L{level+1}_generated_feedback{int(feedback)}_rep{repeat}'
                            result=fixed_run(world,p,branch_saved,level,target,feedback)
                            if level == 1:
                                result['metrics']['original_selected_actions_exact'] = torch.equal(
                                    result['plans'][0]['output']['actions'], entries[1]['output']['actions'])
                                assert result['metrics']['original_selected_actions_exact'], 'Fixed L2 original solve did not replay exactly'
                                result['metrics']['original_physics_exact'] = bool(np.array_equal(
                                    result['execution'][0]['integration'], trace['integration'][step+1:step+11]))
                                assert result['metrics']['original_physics_exact'], 'Fixed L2 physical replay differs from original'
                            detail[key]=result
                            rows.append({'key':key,'level':level,'target_kind':'generated','feedback':feedback,
                                         'repeat':repeat,**result['metrics']})
                            if feedback == (level==2):
                                high_results.append(result)
                            print('BRANCH_COMPLETE',stem,key,result['metrics'],flush=True)
                    # Use actual legal actions as a reachability witness. Check
                    # clipping explicitly; env action clipping otherwise changes
                    # the model's action input without being recorded.
                    evidence_actions=np.concatenate([x['actions'] for x in high_results[0]['execution']])
                    legal=np.clip(evidence_actions,-1,1)
                    restore(world,p,branch_saved)
                    evidence=execute(world,legal)
                    reachable=encode(p,world.infos)[level+1]
                    restore(world,p,branch_saved)
                    replay=execute(world,legal)
                    replay_z=encode(p,world.infos)[level+1]
                    prediction=direct_prediction(p,branch_saved['environment']['infos'],legal,level+1,reachable)
                    proof={'physical_replay_exact': np.array_equal(evidence['integration'],replay['integration']),
                           'replay_target_mse': mse(replay_z,reachable),
                           'witness_model_mse':mse(prediction,reachable),
                           'original_actions_outside_bounds':int(np.count_nonzero(evidence_actions!=legal)),
                           'clipping_preserves_qpos_qvel':bool(np.array_equal(evidence['states'], np.concatenate([x['states'] for x in high_results[0]['execution']]))),
                           'clipping_preserves_integration':bool(np.array_equal(evidence['integration'], np.concatenate([x['integration'] for x in high_results[0]['execution']]))),
                           'actuator_ctrllimited': raw.model.actuator_ctrllimited.tolist(),
                           'actuator_ctrlrange': raw.model.actuator_ctrlrange.tolist(),
                           'crosses_termination':bool(evidence['done'].any()),
                           'target_displacement_xy':float(np.linalg.norm(evidence['states'][-1,:2]-np.asarray(saved['environment']['infos']['xy']).reshape(-1,2)[-1]))}
                    assert proof['physical_replay_exact'], 'Evidence physical replay failed'
                    detail[f'L{level+1}_evidence']={'evidence':evidence,'replay':replay,'target':reachable,'prediction':prediction,'metrics':proof}
                    rows.append({'level':level,'target_kind':'witness',**proof})
                    for repeat in (0,1):
                        key=f'L{level+1}_reachable_rep{repeat}'
                        result=fixed_run(world,p,branch_saved,level,reachable,feedback=level==2)
                        detail[key]=result
                        rows.append({'key':key,'level':level,'target_kind':'reachable','feedback':level==2,
                                     'repeat':repeat,**result['metrics']})
                        print('BRANCH_COMPLETE',stem,key,result['metrics'],flush=True)
                save_torch(out/f'{stem}.pt',{'snapshot':saved,'detail':detail,'noise_frames':frames,'noise_embeddings':embs})
                save_json(out/f'{stem}.json',{'task':task,'step':step,'gpu':gpu,'noise':noise,'rows':rows})
            finally:
                raw = world.envs.unwrapped.envs[0].unwrapped
                if raw.custom_renderer is not None:
                    raw.custom_renderer.close()
                    raw.custom_renderer = None
                world.close()
                del p,world
                gc.collect()
                torch.cuda.empty_cache()


def replay_audit(cfg, model, tasks):
    """Recompute saved real-loop planning inputs without diagnostic wrappers."""
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    rows=[]
    for task in tasks:
        trace=torch.load(ROOT/f'gpu{gpu}_rep0/task_{task:02d}_trace.pt',weights_only=False)
        for step in (0,100,300,340,345):
            snapshots=[x for x in trace['snapshots'] if x['step']==step]
            if not snapshots:continue
            saved=snapshots[0]
            p=build_policy(cfg,model,fake_env())
            support.rng_restore(p,saved['rng'])
            p._steps_taken=step
            action=p.get_action(cpu(saved['environment']['infos']))
            rest=list(p._action_buffer)
            actions=[action]
            if rest:
                actions.extend(p.process['action'].inverse_transform(x.numpy().reshape(1,8)) for x in rest)
            actions=np.stack(actions)
            entries={x['level']:x for x in trace['plans'] if x['env_step']==step}
            checks={'task':task,'step':step,'action_block_exact':np.array_equal(actions,trace['actions'][step:step+len(actions)]),
                    'solver_rng_exact':all(torch.equal(p.solver.level_solvers[i].torch_gen.get_state(),e['rng_after']) for i,e in entries.items()),
                    'n_iters_exact':all(p.solver.level_solvers[i].solve_records[-1]['n_iters']==e['compute']['n_iters'] for i,e in entries.items())}
            rows.append(checks)
            save_json(ROOT/f'closed_loop_logging_audit_gpu{gpu}.json',rows)
            assert all(v for k,v in checks.items() if k not in ('task','step')),checks
            print('SAVED_PLAN_LOGGING_AUDIT_PASS',checks,flush=True)
            del p
            gc.collect()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['measure','branches','audit'],required=True)
    ap.add_argument('--tasks',type=int,nargs='+',default=[0,5,9])
    ap.add_argument('--rep',type=int,default=0)
    args=ap.parse_args()
    cfg=configure()
    model=pe.load_model(cfg).requires_grad_(False)
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
        if args.mode=='measure':
            for task in args.tasks:
                analyze_episode(cfg,model,ROOT/f'gpu{gpu}_rep{args.rep}/task_{task:02d}_trace.pt')
        elif args.mode=='audit':
            replay_audit(cfg,model,args.tasks)
        else:
            branches(cfg,model,args.tasks)


if __name__=='__main__':
    main()
