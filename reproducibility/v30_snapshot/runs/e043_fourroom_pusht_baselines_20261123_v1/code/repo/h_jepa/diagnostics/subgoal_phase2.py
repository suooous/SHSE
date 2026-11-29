"""Resumable, independently seeded stage-two diagnostic evaluation workers."""
import argparse
import copy
import fcntl
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend, sdpa_kernel

from subgoal_phase1 import (configure, build_policy, fake_env, Trace, cpu, support,
                            save_json, save_torch, digest, metadata, pe, swm)
from subgoal_validate import equal
from subgoal_measure import analyze_episode

ROOT = Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage2_20261023')


def config(seed):
    cfg = configure()
    cfg.seed = seed
    cfg.policy = str(ROOT.parent / f'ckpts/ant/ant_hjepa_l3/seed{seed}/ant_hjepa_l3_object.ckpt')
    return cfg


def seed_planner(p, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    for s in p.solver.level_solvers.values():
        s.torch_gen.manual_seed(seed)


def gate(cfg, model):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    path = ROOT / f'gate_seed{cfg.seed}_gpu{gpu}.json'
    bank = torch.load(ROOT / 'bank/task_000.pt', weights_only=False)
    results = []
    for enabled in (False, True):
        p = build_policy(cfg, model, fake_env())
        seed_planner(p, cfg.seed)
        trace = Trace(p) if enabled else None
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            action = p.get_action(cpu(bank['environment']['infos']))
        results.append(dict(action=action, buffer=cpu(list(p._action_buffer)),
            rng=support.rng_capture(p),
            candidates={k:digest(s.init) for k,s in p.solver.level_solvers.items()},
            compute={k:{a:b for a,b in s.solve_records[-1].items() if not a.startswith('wall_clock')}
                     for k,s in p.solver.level_solvers.items()}))
        if trace:
            trace.close()
        del p, trace
        gc.collect()
    checks = {k:equal(results[0][k],results[1][k]) for k in results[0]}
    save_json(path, dict(seed=cfg.seed, gpu=gpu, checks=checks))
    assert all(checks.values()), checks
    print('LOGGING_GATE_PASS', cfg.seed, gpu, checks, flush=True)


def run_episode(cfg, model, task, repetition=0):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    out = ROOT / ('results' if repetition == 0 else f'repeat{repetition}') / f'seed{cfg.seed}'
    out.mkdir(parents=True, exist_ok=True)
    stem = f'task_{task:03d}'
    path = out / f'{stem}_trace.pt'
    summary_path = out / f'{stem}.json'
    if summary_path.exists():
        assert path.exists(), 'Completion marker without trace'
        return path
    p = build_policy(cfg, model)
    world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(64,64), verbose=0)
    world.set_policy(p)
    seed_planner(p, cfg.seed + task)
    initial_rng = support.rng_capture(p)
    tr = Trace(p)
    bank = torch.load(ROOT / 'bank' / f'{stem}.pt', weights_only=False)
    inputs, actions, states, integration, pixels, done, snapshots = [], [], [], [], [], [], []
    first = True
    old_get, old_step = p.get_action, world.step

    def get_action(info, **kw):
        inputs.append(cpu(info))
        if not p._action_buffer:
            snapshots.append(dict(step=p._steps_taken, environment=support.env_capture(world), rng=support.rng_capture(p)))
        action = old_get(info, **kw)
        actions.append(action.copy())
        return action

    def step():
        nonlocal first
        if first:
            support.env_restore(world, bank['environment'])
            support.rng_restore(p, initial_rng)
            assert equal(support.env_capture(world), bank['environment']), 'Full environment restore mismatch'
            assert equal(support.rng_capture(p), initial_rng), 'Planner RNG restore mismatch'
            envmeta = metadata(world, model)
            assert envmeta['offSamples'] == 4
            save_json(out / f'{stem}_environment.json', envmeta)
            s, q = support.raw_state(world)
            integration.append(s); states.append(q)
            pixels.append(np.asarray(world.infos['pixels']).copy())
            first = False
        old_step()
        s, q = support.raw_state(world)
        integration.append(s); states.append(q)
        pixels.append(np.asarray(world.infos['pixels']).copy())
        done.append(np.r_[world.terminateds, world.truncateds])
        if len(actions) % 50 == 0:
            print('PROGRESS', cfg.seed, task, len(actions), flush=True)

    p.get_action, world.step = get_action, step
    payload = torch.load(ROOT.parent / 'validation_20261019/fixed_states.pt', weights_only=False)
    chunk = {**payload, 'data':[copy.deepcopy(payload['data'][task])],
             'episodes_idx':[payload.get('episodes_idx', list(range(50)))[task]]}
    started = time.monotonic()
    try:
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            metrics = world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None,
                goal_offset_steps=cfg.eval.goal_offset_steps, eval_budget=350,
                callables=OmegaConf.to_container(cfg.eval.callables, resolve=True),
                load_eval_trajs_path=chunk, process=p.process,
                start_state_mode='dataset_full', goal_state_mode='dataset_full')
        trace = dict(seed=cfg.seed, task=task, gpu=gpu, inputs=inputs,
            actions=np.stack(actions), states=np.stack(states), integration=np.stack(integration),
            pixels=np.stack(pixels), done=np.stack(done), plans=tr.plans,
            snapshots=snapshots, rng_initial=initial_rng, rng_final=support.rng_capture(p))
        assert len(actions) == 350 and len(states) == 351
        assert np.isfinite(trace['actions']).all() and np.isfinite(trace['states']).all()
        assert equal(snapshots[0]['environment'], bank['environment'])
        assert equal(snapshots[0]['rng'], initial_rng)
        save_torch(path, trace)
        save_json(summary_path, dict(seed=cfg.seed, task=task, gpu=gpu, repetition=repetition,
            budget=350, seconds=time.monotonic()-started, metrics=metrics,
            success=bool(trace['done'][:,0].any()), plans=len(tr.plans), snapshots=len(snapshots),
            full_initial_environment_exact=True, full_initial_rng_exact=True,
            action_outside_fraction=float((np.abs(trace['actions'])>1).mean()),
            action_abs_max=float(np.abs(trace['actions']).max()),
            max_memory_gb=torch.cuda.max_memory_allocated()/2**30,
            hashes={k:digest(trace[k]) for k in ('actions','states','integration','pixels')}))
        print('TASK_COMPLETE', cfg.seed, task, time.monotonic()-started, flush=True)
    finally:
        tr.close()
        raw = world.envs.unwrapped.envs[0].unwrapped
        if raw.custom_renderer is not None:
            raw.custom_renderer.close()
            raw.custom_renderer = None
        world.close()
        del p, world, tr
        gc.collect()
        torch.cuda.empty_cache()
    return path


def validate_measurement(path):
    trace = torch.load(path, weights_only=False)
    measure = json.loads(path.with_name(path.stem.replace('_trace','_measure')+'.json').read_text())
    lookup = {(e['env_step'],e['level']):e for e in trace['plans']}
    differences = []
    for row in measure['rows']:
        if row['source'] != 'generated':
            continue
        level = 1 if row['interface']=='L2->L1' else 2
        entry = lookup[(row['step'],level)]
        expected = entry['final_costs'].min().item()/entry['input']['goal_embed_0'].shape[-1]
        differences.append(abs(expected-row['predicted_mse']))
        assert row['projected_frames']==2 and row['horizon']==2, row
        assert all(np.isfinite(v) for k,v in row.items() if k.endswith(('mse','ratio'))), row
    assert differences and max(differences)<1e-5, max(differences,default=None)
    save_json(path.with_name(path.stem.replace('_trace','_validation')+'.json'),
              dict(generated_rows=len(differences), max_cost_mse_difference=max(differences), passed=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    ap.add_argument('--tasks', type=int, nargs='+')
    ap.add_argument('--repetition', type=int, default=0)
    args = ap.parse_args()
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    lock = (ROOT/f'worker_gpu{gpu}.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs = json.loads((ROOT/'jobs.json').read_text())
    try:
        for seed in args.seeds:
            cfg = config(seed)
            (ROOT/f'eval_seed{seed}.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
            model = pe.load_model(cfg).eval().requires_grad_(False)
            gate(cfg,model)
            tasks = args.tasks if args.tasks is not None else [j['task'] for j in jobs if j['seed']==seed and j['gpu']==gpu]
            for task in tasks:
                save_json(ROOT/f'worker_gpu{gpu}.json',dict(status='running',seed=seed,task=task,pid=os.getpid(),time=time.time()))
                path = run_episode(cfg,model,task,args.repetition)
                with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                    analyze_episode(cfg,model,path)
                validate_measurement(path)
                gc.collect()
            del model
            gc.collect()
            torch.cuda.empty_cache()
        save_json(ROOT/f'worker_gpu{gpu}.json',dict(status='complete',pid=os.getpid(),time=time.time()))
    except BaseException as exc:
        save_json(ROOT/f'worker_gpu{gpu}.json',dict(status='failed',error=repr(exc),pid=os.getpid(),time=time.time()))
        raise


if __name__=='__main__':
    main()
