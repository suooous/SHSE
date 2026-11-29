"""Controlled stage-one AntMaze subgoal diagnostics; never modifies the planner.

Run with the existing hjepa environment and explicit CUDA/EGL device binding.
The immutable state_support.py archive supplies the previously verified full
MuJoCo/wrapper/RNG capture and restore routines.
"""
import argparse
import copy
import gc
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'h_jepa'))
import planning_eval as pe
import stable_worldmodel as swm

ROOT = Path('/data/wgh/hjepa-history/legacy/home_data/subgoal_stage1_20261023')
spec = importlib.util.spec_from_file_location('phase1_state_support', ROOT / 'state_support.py')
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)
save_json, save_torch, digest = support.save_json, support.save_torch, support.digest


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(v) for v in value)
    return copy.deepcopy(value)


def configure():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    cfg = pe.load_eval_config('ant_l3')
    cfg.seed = 42
    cfg.policy = str(ROOT.parent / 'ckpts/ant/ant_hjepa_l3/seed42/ant_hjepa_l3_object.ckpt')
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 700
    cfg.eval.num_eval = 1
    cfg.eval.start_state_mode = cfg.eval.goal_state_mode = 'dataset_full'
    return cfg


def build_policy(cfg, model, env=None):
    process = pe._build_eval_process_from_policy_normalizer(cfg, model=model)
    p = pe._build_policy(cfg, process, {'pixels': pe.img_transform(cfg), 'goal': pe.img_transform(cfg)}, model=model)
    if env is not None:
        p.set_env(env)
    return p


def fake_env():
    return SimpleNamespace(num_envs=1, action_space=gym.spaces.Box(-1, 1, (1, 8), dtype=np.float32))


class Trace:
    """Copy existing tensors only: no model calls, sampling, or tensor changes."""
    def __init__(self, policy):
        self.policy, self.plans, self.originals = policy, [], []
        for level, solver in policy.solver.level_solvers.items():
            old_solve, old_init, old_cost = solver.solve, solver.init_action, solver.model.get_cost
            active = {}
            self.originals.append((solver, old_solve, old_init, old_cost))

            def initialize(*a, s=solver, original=old_init, active=active, **kw):
                original(*a, **kw)
                active['candidates_hash'] = digest(s.init)
                active['candidates_shape'] = list(s.init.shape)

            def cost(info, actions, original=old_cost, active=active):
                v = original(info, actions)
                if active['cost_calls'] == 0:
                    active['initial_costs'] = cpu(v)
                if not torch.is_grad_enabled():
                    active['final_costs'] = cpu(v)
                active['cost_calls'] += 1
                return v

            def solve(*a, s=solver, lvl=level, original=old_solve, active=active, **kw):
                info = kw.get('info_dict', a[0] if a else None)
                active.clear()
                active.update(level=lvl, env_step=policy._steps_taken,
                              input=cpu(info), cost_calls=0,
                              rng_before=cpu(s.torch_gen.get_state()))
                result = original(*a, **kw)
                active.update(output=cpu(result), rng_after=cpu(s.torch_gen.get_state()),
                              compute=copy.deepcopy(s.solve_records[-1]))
                self.plans.append(copy.deepcopy(active))
                return result

            solver.solve, solver.init_action, solver.model.get_cost = solve, initialize, cost

    def close(self):
        for s, solve, init, cost in self.originals:
            s.solve, s.init_action, s.model.get_cost = solve, init, cost


def metadata(world, model):
    from OpenGL import GL, EGL
    raw = world.envs.unwrapped.envs[0].unwrapped
    renderer = raw.custom_renderer
    renderer._gl_context.make_current()
    # EGL device path identifies the physical rendering GPU, independently of CUDA.
    import ctypes
    import mujoco.egl as mjegl
    current_display = ctypes.cast(EGL.eglGetCurrentDisplay(), ctypes.c_void_p).value
    matches = []
    for idx, device in enumerate(mjegl.EGL.eglQueryDevicesEXT()):
        display = mjegl.EGL.eglGetPlatformDisplayEXT(mjegl.EGL.EGL_PLATFORM_DEVICE_EXT, device, None)
        if ctypes.cast(display, ctypes.c_void_p).value == current_display:
            matches.append(idx)
    device_path = {'actual_egl_display_device_indices': matches}
    assert matches == [int(os.environ['MUJOCO_EGL_DEVICE_ID'])], device_path
    return {'pid': os.getpid(), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'egl_device_requested': os.environ.get('MUJOCO_EGL_DEVICE_ID'),
            'egl_device_path': device_path,
            'cuda_name': torch.cuda.get_device_name(),
            'cuda_properties': str(torch.cuda.get_device_properties(0)),
            'gl': {k: GL.glGetString(v).decode() for k, v in
                   [('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION)]},
            'offSamples': int(renderer._mjr_context.offSamples),
            'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_tf32': torch.backends.cudnn.allow_tf32,
            'levels': [{'level': i, 'stride': m.temporal_stride, 'window': m.temporal_window_size}
                       for i, m in enumerate(model.jepas if hasattr(model, 'jepas') else
                           [model.get_level(j) for j in range(1, 4)], 1)]}


def run_episode(cfg, model, task, rep, budget):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    out = ROOT / f'gpu{gpu}_rep{rep}'
    out.mkdir(exist_ok=True)
    stem = f'task_{task:02d}'
    if (out / f'{stem}.json').exists():
        return
    random.seed(42 + task)
    np.random.seed(42 + task)
    torch.manual_seed(42 + task)
    p = build_policy(cfg, model)
    world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(64, 64), verbose=0)
    world.set_policy(p)
    tr = Trace(p)
    saved = torch.load(ROOT / 'bank' / f'{stem}.pt', weights_only=False)
    inputs, actions, states, integration, pixels, done, snapshots = [], [], [], [], [], [], []
    first = True
    old_get, old_step = p.get_action, world.step

    def get_action(info, **kw):
        inputs.append(cpu(info))
        if not p._action_buffer:
            snapshots.append({'step': p._steps_taken, 'environment': support.env_capture(world),
                              'rng': support.rng_capture(p)})
        a = old_get(info, **kw)
        actions.append(a.copy())
        return a

    def step():
        nonlocal first
        if first:
            support.env_restore(world, saved['environment'])
            support.rng_restore(p, saved['rng'])
            assert np.array_equal(support.raw_state(world)[0], saved['environment']['integration'])
            save_json(out / f'{stem}_environment.json', metadata(world, model))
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
            print(f'PROGRESS gpu={gpu} rep={rep} task={task} steps={len(actions)}', flush=True)

    p.get_action, world.step = get_action, step
    payload = torch.load(ROOT.parent / 'validation_20261019/fixed_states.pt', weights_only=False)
    chunk = {**payload, 'data': [copy.deepcopy(payload['data'][task])],
             'episodes_idx': [payload.get('episodes_idx', list(range(50)))[task]]}
    t0 = time.monotonic()
    try:
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            metrics = world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None,
                goal_offset_steps=cfg.eval.goal_offset_steps, eval_budget=budget,
                callables=OmegaConf.to_container(cfg.eval.callables, resolve=True),
                load_eval_trajs_path=chunk, process=p.process,
                start_state_mode='dataset_full', goal_state_mode='dataset_full')
        trace = {'inputs': inputs, 'actions': np.stack(actions), 'states': np.stack(states),
                 'integration': np.stack(integration), 'pixels': np.stack(pixels),
                 'done': np.stack(done), 'plans': tr.plans, 'snapshots': snapshots,
                 'rng_final': support.rng_capture(p)}
        assert len(actions) == budget and len(states) == budget + 1
        assert np.isfinite(trace['actions']).all() and np.isfinite(trace['states']).all()
        save_torch(out / f'{stem}_trace.pt', trace)
        save_json(out / f'{stem}.json', {'task': task, 'gpu': gpu, 'rep': rep, 'budget': budget,
                  'seconds': time.monotonic() - t0, 'metrics': metrics,
                  'plans': len(tr.plans), 'snapshots': len(snapshots),
                  'max_memory_gb': torch.cuda.max_memory_allocated() / 2**30,
                  'hashes': {k: digest(trace[k]) for k in ('actions', 'states', 'integration', 'pixels')}})
        print(f'TASK_COMPLETE gpu={gpu} rep={rep} task={task} seconds={time.monotonic()-t0:.1f}', flush=True)
    finally:
        tr.close()
        world.close()
        del p, world, tr
        gc.collect()
        torch.cuda.empty_cache()


def logging_gate(cfg, model, tasks):
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    rows = []
    for task in tasks:
        saved = torch.load(ROOT / 'bank' / f'task_{task:02d}.pt', weights_only=False)
        results = []
        for enabled in [False, True]:
            p = build_policy(cfg, model, fake_env())
            support.rng_restore(p, saved['rng'])
            tr = Trace(p) if enabled else None
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                action = p.get_action(cpu(saved['environment']['infos']))
            result = {'action': action, 'buffer': torch.stack(list(p._action_buffer)),
                      'rng': support.rng_capture(p),
                      'candidates': {i: digest(s.init) for i, s in p.solver.level_solvers.items()},
                      'compute': {i: {k: v for k, v in s.solve_records[-1].items()
                                     if not k.startswith('wall_clock')}
                                  for i, s in p.solver.level_solvers.items()}}
            if tr:
                tr.close()
            results.append(result)
            del p, tr
            gc.collect()
        a, b = results
        checks = {'action_exact': np.array_equal(a['action'], b['action']),
                  'buffer_exact': torch.equal(a['buffer'], b['buffer']),
                  'optimized_candidates_exact': a['candidates'] == b['candidates'],
                  'compute_exact': a['compute'] == b['compute'],
                  'torch_cpu_rng_exact': torch.equal(a['rng']['torch_cpu'], b['rng']['torch_cpu']),
                  'torch_cuda_rng_exact': torch.equal(a['rng']['torch_cuda'], b['rng']['torch_cuda']),
                  'solver_rng_exact': all(torch.equal(a['rng']['solvers'][i], b['rng']['solvers'][i]) for i in (1,2,3))}
        rows.append({'task': task, **checks})
        save_json(ROOT / f'logging_gate_gpu{gpu}.json', rows)
        assert all(checks.values()), checks
        print('LOGGING_GATE_PASS', task, checks, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['episode', 'gate'], default='episode')
    ap.add_argument('--tasks', type=int, nargs='+', default=[0, 5, 9])
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--budget', type=int, default=350)
    args = ap.parse_args()
    cfg = configure()
    (ROOT / 'eval_config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
    model = pe.load_model(cfg).requires_grad_(False)
    if args.mode == 'gate':
        logging_gate(cfg, model, args.tasks)
        return
    for task in args.tasks:
        run_episode(cfg, model, task, args.rep, args.budget)


if __name__ == '__main__':
    main()
