"""One frozen official AntMaze task. Imports do not launch any work."""
import copy
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

from io_utils import ROOT, W, cpu, digest, load, now, read, runtime_imports, save, seeds_all, settings, sha, verify, write


def stable_renderer(world):
    raw = world.envs.unwrapped.envs[0].unwrapped
    old = getattr(raw, 'custom_renderer', None)
    if old is not None:
        old.close()
        raw.custom_renderer = None
    raw.model.vis.quality.offsamples = 0
    raw.initialize_renderer()
    assert raw.custom_renderer._mjr_context.offSamples == 0


def main():
    verify()
    import numpy as np
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from omegaconf import OmegaConf
    import physics
    from interface import Interface
    settings()
    job = read(ROOT/'JOBS.json')[sys.argv[1]]
    planner_seed = job['seed']+job['task']
    seeds_all(planner_seed)
    pe, swm = runtime_imports()
    cfg = pe.load_eval_config('ant_l3')
    cfg.seed = job['seed']
    cfg.cache_dir = str(W/'legacy/home_data')
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 700
    cfg.policy = str(ROOT/'assets'/f"seed{job['seed']}"/'ant_hjepa_l3_object.ckpt')
    model = pe.load_model(cfg)
    assert model.num_levels == 3
    process = pe._build_eval_process_from_policy_normalizer(cfg, model=model)
    policy = pe._build_policy(cfg, process, {k: pe.img_transform(cfg) for k in ('pixels', 'goal')}, model=model)
    world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(64, 64), verbose=0)
    stable_renderer(world)
    world.set_policy(policy)
    for s in policy.solver.level_solvers.values():
        s.torch_gen.manual_seed(planner_seed)
    assert [s.num_samples for s in policy.solver.level_solvers.values()] == [100, 100, 400]
    assert all(s.n_steps == 90 for s in policy.solver.level_solvers.values())
    assert policy.eval_budget == 350 and policy.flatten_receding_horizon == 10
    assert all(not m.training and m.temporal_window_size == 1 for m in policy.solver.level_models)
    assert policy.solver.level_models[1].temporal_stride == 2
    bank_path = ROOT/'banks'/f"r42_t{job['task']}.pt"
    assert sha(bank_path) == read(ROOT/'BANK_MANIFEST.json')[str(bank_path)]
    bank = load(bank_path)
    assert bank['content_hash'] == digest({k: v for k, v in bank.items() if k != 'content_hash'})
    out = ROOT/'attempts'/job['key']
    assert not out.exists(), 'no overwrite/resume'
    out.mkdir(parents=True)
    started = time.time()
    step = 0
    actions, flags, states, inputs, solve_rows = [], [], [], [], []
    active, counts = {}, {}
    graph = None
    epoch_last = 0.

    def progress(status, force=False):
        nonlocal epoch_last
        if force or time.time()-epoch_last >= 3:
            write(ROOT/'progress'/f"{job['key']}.json", dict(updated=now(), epoch=time.time(),
                  pid=os.getpid(), job=job, step=step, status=status, attempt=str(out),
                  elapsed=time.time()-started))
            epoch_last = time.time()

    def guard():
        limit = read(ROOT/'RUN_TIMING.json')
        sequence_stop = W/'runs/e048_e049_sequence_20261126/STOP'
        if (ROOT/'STOP').exists() or sequence_stop.exists() or time.time() > limit['deadline_epoch']:
            raise InterruptedError('STOP/deadline')
        if job['phase'] == 'engineering' and time.time() > limit['engineering_deadline_epoch']:
            raise InterruptedError('engineering deadline')

    def interrupted(signum, frame):
        raise InterruptedError(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    # Observer hooks wrap the native child solve before the interface wrapper.
    if job.get('log', True):
        for level, s in policy.solver.level_solvers.items():
            old_cost, old_solve = s.model.get_cost, s.solve

            def cost(info, x, _s=s, _old=old_cost):
                value = _old(info, x)
                assert bool(torch.isfinite(value).all()), 'nonfinite cost'
                v = active[_s.level]
                if torch.is_grad_enabled():
                    i = len(v['costs'])
                    v['costs'].append(cpu(value))
                    if i in (0, 1, 5, 10, 20, 40):
                        v['snapshots'][i] = cpu(x)
                    if i == 0:
                        v['initial'] = cpu(x)
                        def grad(g, _v=v):
                            assert bool(torch.isfinite(g).all()), 'nonfinite gradient'
                            _v['grad_norms'].append(float(g.norm()))
                            return g
                        x.register_hook(grad)
                else:
                    v.update(final=cpu(x), final_costs=cpu(value))
                return value

            def solve(*args, _s=s, _old=old_solve, **kwargs):
                guard()
                counts[_s.level] = counts.get(_s.level, 0)+1
                branch = graph.branch if graph is not None else 'native'
                key = f'{step:04d}_l{_s.level}_{counts[_s.level]:04d}_{branch}'
                info = args[0] if args else kwargs['info_dict']
                active[_s.level] = dict(level=_s.level, physical_step=step, branch=branch,
                    input=cpu(info), planning_kwargs=cpu(kwargs), costs=[], grad_norms=[], snapshots={},
                    pre_rng=cpu(_s.torch_gen.get_state()), config=vars(_s._config))
                tick = time.time()
                result = _old(*args, **kwargs)
                v = active[_s.level]
                assert bool(torch.isfinite(result['actions']).all())
                v.update(output=cpu(result), record=cpu(_s.solve_records[-1]),
                         post_rng=cpu(_s.torch_gen.get_state()), seconds=time.time()-tick,
                         snapshot_timing='pre_update; final post_update')
                v['snapshots']['last'] = v['final']
                v['winner'] = cpu(torch.argmin(v['final_costs'], dim=1))
                save(out/'solves'/f'{key}.pt', v)
                solve_rows.append(dict(key=key, branch=branch, level=_s.level, step=step,
                     n_iters=v['record']['n_iters'], seconds=v['seconds'],
                     num_samples=v['record']['num_samples'],
                     optimized_candidates=(24 if job['arm']=='G' and branch=='midpoint' else v['record']['num_samples']),
                     initial_hash=digest(v['initial']), post_rng_hash=digest(v['post_rng'])))
                progress('solving')
                return result
            s.model.get_cost, s.solve = cost, solve

    if not job.get('raw_native'):
        graph = Interface(policy, job)
        policy.get_action = graph.get_action
    original_action = policy.get_action

    def get_action(info, **kwargs):
        guard()
        inputs.append(digest(info))
        if graph is not None:
            graph.success = any(f[0] for f in flags)
        if (step % 10 == 0 or step % 10 == 5) and job.get('log', True):
            save(out/'boundaries'/f'{step:04d}.pt', dict(input=cpu(info), physical=physics.env_capture(world),
                 steps_taken=policy._steps_taken, buffer=cpu(list(policy._action_buffer)),
                 solver_rng={l: s.torch_gen.get_state() for l, s in policy.solver.level_solvers.items()}))
        value = original_action(info, **kwargs)
        assert np.isfinite(value).all()
        actions.append(np.asarray(value).copy())
        return value
    policy.get_action = get_action

    def neutral(init, goal, *modes):
        init.clear()
        init.update(copy.deepcopy(bank['neutral']['init']))
        goal.clear()
        goal.update(copy.deepcopy(bank['neutral']['goal']))
    world._apply_xy_neutral_eval_state = neutral
    old_step = world.step

    def physical_step():
        nonlocal step
        if step == 0:
            policy.reset()
            physics.env_restore(world, bank['environment'])
            world.states = copy.deepcopy(bank['world_state'])
            world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
            world.terminateds = np.zeros(1, dtype=bool)
            world.truncateds = np.zeros(1, dtype=bool)
            assert digest(physics.env_capture(world)) == digest(bank['environment'])
            seeds_all(planner_seed)
            for s in policy.solver.level_solvers.values():
                s.torch_gen.manual_seed(planner_seed)
            save(out/'initial.pt', dict(environment=physics.env_capture(world), task=job['task'],
                  python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                  torch_cuda=torch.cuda.get_rng_state(), solver_rng={l:s.torch_gen.get_state() for l,s in policy.solver.level_solvers.items()}))
            states.append(physics.raw_state(world)[0])
        old_step()
        step += 1
        states.append(physics.raw_state(world)[0])
        flags.append([bool(world.terminateds[0]), bool(world.truncateds[0])])
        progress('stepping')
        if job.get('stop_at') and step >= job['stop_at']:
            raise InterruptedError('prespecified STOP gate')
        if job.get('limit') and step >= job['limit']:
            raise InterruptedError('prespecified engineering endpoint')
    world.step = physical_step
    payload = load(ROOT/'assets/tasks.pt')
    chunk = {**payload, 'data':[payload['data'][job['task']]], 'episodes_idx':[job['task']]}
    save(out/'identity.pt', dict(job=job, task=cpu(chunk), config=OmegaConf.to_container(cfg, resolve=True),
         checkpoint_sha=sha(cfg.policy), normalizer_sha=sha(Path(cfg.policy).with_name('normalizer.pt')),
         bank_sha=sha(bank_path), process=process, num_levels=model.num_levels))
    complete = False
    error = None
    metrics = None
    try:
        progress('loaded', True)
        if job.get('load_gate'):
            write(ROOT/'load_ready'/f"{job['key']}.json", dict(pid=os.getpid(), updated=now()))
            keys = [k for k,j in read(ROOT/'JOBS.json').items() if j['phase']==job['phase'] and j.get('load_gate')]
            barrier_started = time.time()
            while not all((ROOT/'load_ready'/f'{k}.json').exists() for k in keys):
                guard()
                assert time.time()-barrier_started < 900, '16worker load barrier timeout'
                progress('load_barrier')
                time.sleep(.25)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            metrics = world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None,
                load_eval_trajs_path=chunk, goal_offset_steps=cfg.eval.goal_offset_steps, eval_budget=350,
                callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), process=process,
                start_state_mode='xy_neutral', goal_state_mode='xy_neutral')
        complete = True
    except InterruptedError as exc:
        if job.get('limit') and step == job['limit'] and not job.get('expected_stop'):
            complete = True
        else:
            error = repr(exc)
    except BaseException as exc:
        error = repr(exc)
        traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        trace = dict(states=np.asarray(states), actions=np.asarray(actions), flags=np.asarray(flags),
                     input_hashes=inputs, solves=solve_rows)
        save(out/'trajectory.pt', trace)
        save(out/'SHSE_EVENTS.pt', [] if graph is None else graph.events)
        write(out/'solve_records.json', pe.pop_solve_records(policy.solver))
        events = [] if graph is None else graph.events
        result = dict(job=job, attempt=str(out), complete=complete, error=error, steps=step,
             initialization_steps=5, success=int(any(f[0] for f in flags)), elapsed=time.time()-started,
             seconds=time.time()-started, updated=now(), metrics=metrics,
             side_calls=0 if graph is None else graph.side_calls,
             eligible=sum(e['kind']=='native' and e['eligible'] for e in events),
             intervened=any(e.get('selected')=='side' for e in events),
             side_restored=all(e.get('side_restored') for e in events if e['kind']=='midpoint'),
             trajectory_sha=sha(out/'trajectory.pt'), initial_hash=digest(load(out/'initial.pt')) if (out/'initial.pt').exists() else None,
             native_seconds=0 if graph is None else graph.native_seconds,
             side_seconds=0 if graph is None else graph.side_seconds,
             peak_memory_bytes=torch.cuda.max_memory_allocated(), planner_seed=planner_seed,
             component_hashes={k:digest(v) for k,v in trace.items() if k!='solves'})
        write(out/'RESULT.json', result)
        write(ROOT/'receipts'/f"{job['key']}.json", result)
        progress('complete' if complete else 'interrupted', True)
        raw = world.envs.unwrapped.envs[0].unwrapped
        if getattr(raw, 'custom_renderer', None) is not None:
            raw.custom_renderer.close()
            raw.custom_renderer = None
        world.close()
    return 0 if complete else 2


if __name__ == '__main__':
    raise SystemExit(main())
