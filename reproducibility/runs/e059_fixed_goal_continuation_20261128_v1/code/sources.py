"""Frozen E040 native-state sources and full in-process branch restoration.

The preparation CLI uses CPU-only torch loads; importing starts no jobs.
World construction/reset is for authorized engineering/formal workers only.
"""
import copy
import heapq
import math
import os
import random
from collections import deque
from pathlib import Path

import numpy as np
from io_utils import ROOT, W, cpu, digest, load, now, read, runtime_imports, save, seeds_all, sha, write


def _buffers(policy):
    return [{n: cpu(b) for n, b in m.named_buffers()} for m in policy.solver.level_models]


def _restore_buffers(policy, values):
    import torch
    for model, saved in zip(policy.solver.level_models, values):
        device = next(model.parameters()).device
        for name, value in saved.items():
            parent, _, leaf = name.rpartition('.')
            module = model.get_submodule(parent) if parent else model
            module._buffers[leaf] = value.to(device).clone()


def build_world(seed, task):
    """Return (world, policy, cfg, process, metadata), counting reset's 5 steps."""
    import torch
    from omegaconf import OmegaConf
    from bank import config, stable_renderer
    pe, swm = runtime_imports()
    seeds_all(int(seed) + int(task))
    cfg = config(int(seed))
    model = pe.load_model(cfg)
    process = pe._build_eval_process_from_policy_normalizer(cfg, model=model)
    policy = pe._build_policy(cfg, process, {'pixels': pe.img_transform(cfg), 'goal': pe.img_transform(cfg)}, model=model)
    world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(64, 64), verbose=0)
    stable_renderer(world)
    world.set_policy(policy)
    # One raw reset initializes Gym wrappers. The MazeEnv reset itself performs
    # five underlying random stabilization actions. No evaluator neutral settling.
    world.reset(seed=42 + int(task))
    world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
    world.terminateds = np.zeros(1, dtype=bool)
    world.truncateds = np.zeros(1, dtype=bool)
    policy._e046_checkpoint_buffers = _buffers(policy)
    properties = [dict(level=i + 1, training=m.training,
                       temporal_window_size=m.temporal_window_size,
                       temporal_stride=m.temporal_stride)
                  for i, m in enumerate(policy.solver.level_models)]
    assert all(not p['training'] and p['temporal_window_size'] == 1 for p in properties)
    assert properties[1]['temporal_stride'] == properties[2]['temporal_stride'] == 2
    assert policy.solver._level_plan_config(2).action_cost_weight == 0
    assert [policy.solver.level_solvers[l].num_samples for l in (1, 2, 3)] == [100, 100, 400]
    assert all(policy.solver.level_solvers[l].n_steps == 90 for l in (1, 2, 3))
    return world, policy, cfg, process, dict(initialization_steps=5, model_properties=properties,
        checkpoint_buffers_digest=digest(policy._e046_checkpoint_buffers),
        source_context='raw historical witness before policy preparation; native init overwritten per solve')


def restore_source(world, policy, source):
    """Restore exact pre-policy witness; return its raw, unprepared info dict.

    Static condition: native hierarchy intentionally ignores observation actions;
    rollout receives embed_0; zero action cost avoids action-encoding queue updates.
    All modules eval(). Thus buffers equal frozen checkpoint buffers. Engineering
    verifies native solve identity and buffer invariance; no warm-start claim.
    """
    import torch
    import physics
    path = Path(source['witness'])
    assert sha(path) == source['witness_sha256']
    witness = load(path)
    policy.reset()
    _restore_buffers(policy, policy._e046_checkpoint_buffers)
    for solver in policy.solver.level_solvers.values():
        if hasattr(solver, 'init'):
            delattr(solver, 'init')
        solver.solve_records.clear()
    physics.env_restore(world, witness['environment'])
    world.infos = cpu(witness['input'])
    world.states = cpu(witness['input'].get('observation'))
    world.terminateds = np.zeros(1, dtype=bool)
    world.truncateds = np.zeros(1, dtype=bool)
    world.rewards = np.zeros(1)
    world.envs.unwrapped._autoreset_envs = np.zeros(1, dtype=bool)
    policy._steps_taken = int(witness['steps_taken'])
    policy._policy_call_count = int(witness['steps_taken']) // 10
    policy._action_buffer = deque(cpu(witness['action_buffer']), maxlen=policy.flatten_receding_horizon)
    assert not policy._action_buffer and policy._steps_taken == int(source['step'])
    random.setstate(witness['python'])
    np.random.set_state(witness['numpy'])
    torch.set_rng_state(witness['torch_cpu'])
    torch.cuda.set_rng_state(witness['torch_cuda'])
    for level, value in witness['solver_rng'].items():
        policy.solver.level_solvers[int(level)].torch_gen.set_state(value)
    assert digest(physics.env_capture(world)) == digest(witness['environment'])
    assert digest(world.infos) == digest(witness['input'])
    return cpu(witness['input'])


def capture_context(world, policy):
    import physics
    import torch
    return dict(environment=physics.env_capture(world), states=cpu(world.states),
        rewards=cpu(world.rewards), terminateds=cpu(world.terminateds), truncateds=cpu(world.truncateds),
        autoreset=cpu(world.envs.unwrapped._autoreset_envs),
        buffers=_buffers(policy), steps_taken=policy._steps_taken, policy_call_count=policy._policy_call_count,
        action_buffer=cpu(list(policy._action_buffer)), python=random.getstate(), numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state().clone(), torch_cuda=torch.cuda.get_rng_state().clone(),
        solvers={int(l): dict(rng=cpu(s.torch_gen.get_state()),
                   init=cpu(s.init) if hasattr(s, 'init') else None,
                   records=copy.deepcopy(s.solve_records))
                 for l, s in policy.solver.level_solvers.items()})


def restore_context(world, policy, snapshot):
    import physics
    import torch
    physics.env_restore(world, snapshot['environment'])
    for name in ('states', 'rewards', 'terminateds', 'truncateds'):
        setattr(world, name, cpu(snapshot[name]))
    world.envs.unwrapped._autoreset_envs = cpu(snapshot['autoreset'])
    _restore_buffers(policy, snapshot['buffers'])
    policy._steps_taken = snapshot['steps_taken']
    policy._policy_call_count = snapshot['policy_call_count']
    policy._action_buffer = deque(cpu(snapshot['action_buffer']), maxlen=policy.flatten_receding_horizon)
    for l, saved in snapshot['solvers'].items():
        solver = policy.solver.level_solvers[int(l)]
        solver.torch_gen.set_state(saved['rng'])
        if saved['init'] is None:
            if hasattr(solver, 'init'):
                delattr(solver, 'init')
        else:
            solver.init = torch.nn.Parameter(saved['init'].to(solver.device).clone())
        solver.solve_records[:] = copy.deepcopy(saved['records'])
    random.setstate(snapshot['python'])
    np.random.set_state(snapshot['numpy'])
    torch.set_rng_state(snapshot['torch_cpu'])
    torch.cuda.set_rng_state(snapshot['torch_cuda'])


def path_distance(world, xy=None, goal=None, success=False):
    """Collision-checked center-graph path length in maze-cell units.

    Four-neighbor cell-center edges form valid traversable paths. Endpoints
    connect to every visible center (and directly to each other if visible).
    This is a graph approximation, not the exact continuous geodesic. Segment
    visibility uses every grid-boundary crossing, so it never cuts through a
    wall cell. Privileged XY is an offline diagnostic only.
    """
    if success:
        return 0.0
    raw = world.envs.unwrapped.envs[0].unwrapped
    grid = np.asarray(raw.maze_map)
    xy = np.asarray(raw.data.qpos[:2] if xy is None else xy, dtype=float).reshape(2)
    goal = np.asarray(world.infos['goal_xy'] if goal is None else goal, dtype=float).reshape(-1, 2)[-1]
    unit = float(raw._maze_unit)
    free = [(i, j) for i in range(grid.shape[0]) for j in range(grid.shape[1]) if grid[i, j] == 0]
    def valid(point):
        i, j = raw.xy_to_ij(point)
        return 0 <= i < grid.shape[0] and 0 <= j < grid.shape[1] and grid[i, j] == 0
    if not valid(xy) or not valid(goal):
        raise ValueError('diagnostic endpoint lies outside a traversable maze cell')
    def visible(a, b):
        # Test midpoint of each interval separated by a cell boundary, plus
        # both endpoints and tiny one-sided offsets around every crossing.
        ts = [0., 1.]
        for axis, count, offset in [(0, grid.shape[1], raw._offset_x), (1, grid.shape[0], raw._offset_y)]:
            delta = b[axis] - a[axis]
            if abs(delta) <= 1e-12:
                continue
            for n in range(count + 1):
                boundary = (n - .5) * unit - offset
                t = (boundary - a[axis]) / delta
                if 0 < t < 1:
                    ts.append(float(t))
        ts = sorted(set(ts))
        tests = ts + [(l + r) / 2 for l, r in zip(ts, ts[1:])]
        return all(valid(a + t * (b - a)) for t in tests)
    if visible(xy, goal):
        return float(np.linalg.norm(xy - goal)) / unit
    centers = {cell: np.asarray(raw.ij_to_xy(cell), dtype=float) for cell in free}
    goal_links = {cell: float(np.linalg.norm(point - goal)) for cell, point in centers.items() if visible(point, goal)}
    dist = {}; queue = []
    for cell, point in centers.items():
        if visible(xy, point):
            dist[cell] = float(np.linalg.norm(xy - point));heapq.heappush(queue, (dist[cell], cell))
    best = math.inf
    while queue:
        distance, cell = heapq.heappop(queue)
        if distance != dist[cell] or distance >= best:
            continue
        if cell in goal_links:
            best = min(best, distance + goal_links[cell])
        for di, dj in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
            neighbor = (cell[0] + di, cell[1] + dj)
            if neighbor not in centers:
                continue
            candidate = distance + unit
            if candidate < dist.get(neighbor, math.inf):
                dist[neighbor] = candidate;heapq.heappush(queue, (candidate, neighbor))
    if not math.isfinite(best):
        raise ValueError('no traversable graph path to task goal')
    return best / unit


def prepare():
    """Freeze selected states using only historical B eligibility and metadata."""
    old = W / 'runs/e040_subgoal_commitment_20261122_v1'
    sources = {}; manifest = {}; missing = []; per_model = {}; native_sample_steps = []
    def record(path):
        path = Path(path); key = str(path.resolve())
        manifest.setdefault(key, sha(path))
        return key, manifest[key]
    for seed in (42, 43, 44):
        per_model[str(seed)] = dict(early=0, late=0)
        for task in range(50):
            receipt = old / 'done' / f'F_B_s{seed}_t{task}.json'
            record(receipt); row = read(receipt)
            assert row['complete'] and not row['error'] and row['steps'] == 350
            attempt = Path(row['attempt'])
            events_path = attempt / 'COMMITMENT.pt'; calls_path = attempt / 'COMPUTE.pt'
            trajectory_path = attempt / 'trajectory.pt'
            for path in (events_path, calls_path, trajectory_path):
                record(path)
            events = load(events_path); calls = load(calls_path); trajectory = load(trajectory_path)
            native = {(int(c['physical_step']), int(c['level'])): attempt / 'solves' / f'{i + 1:04d}.pt'
                      for i, c in enumerate(calls) if c['branch'] == 'native'}
            eligible = [int(e['physical_step']) for e in events if e['eligible']
                        and int(e['physical_step']) % 20 == 10
                        and int(e['physical_step']) <= 330
                        and not np.asarray(trajectory['flags'][:int(e['physical_step']), 0]).any()]
            for position, choices in [('early', eligible), ('late', [t for t in eligible if t >= 100])]:
                if not choices:
                    missing.append(dict(seed=seed, task=task, position=position,
                        reason='no eligible native midpoint with >=20 remaining steps and no prior success',
                        structural=True));continue
                step = min(choices)
                key = f's{seed}_t{task}_{position}_{step:04d}'
                witness_path = attempt / 'witnesses' / f'{step:04d}.pt'
                _, witness_sha = record(witness_path)
                witness = load(witness_path)
                assert int(witness['steps_taken']) == step and not witness['action_buffer']
                assert digest(witness['input']) == trajectory['input_hashes'][step]
                assert digest(witness['environment']['infos']) == digest(witness['input'])
                native_solves = {}
                for level in (1, 2, 3):
                    path = native[(step, level)];record(path)
                    archived = load(path)
                    assert archived['branch'] == 'native' and int(archived['level']) == level and int(archived['physical_step']) == step
                    assert int(archived['record']['horizon']) > 1 if level == 3 else int(archived['record']['horizon']) == 2
                    native_solves[str(level)] = str(path.resolve())
                n1_solves = {}
                if position == 'early':
                    n1_receipt = W / 'runs/e041_fixed_feedback_controls_20261123_v1/done' / f'F_N1_s{seed}_t{task}.json'
                    if n1_receipt.exists():
                        record(n1_receipt); n1_row = read(n1_receipt); n1_attempt = Path(n1_row['attempt'])
                        n1_trace_path = n1_attempt / 'trajectory.pt'; n1_calls_path = n1_attempt / 'COMPUTE.pt'
                        record(n1_trace_path); record(n1_calls_path)
                        n1_trace = load(n1_trace_path); n1_calls = load(n1_calls_path)
                        assert np.array_equal(n1_trace['states'][:step + 1], trajectory['states'][:step + 1])
                        assert n1_trace['input_hashes'][step] == trajectory['input_hashes'][step]
                        for i, call in enumerate(n1_calls):
                            if int(call['physical_step']) == step and call['branch'] == 'side':
                                path = n1_attempt / 'solves' / f'{i + 1:04d}.pt'; record(path)
                                n1_solves[str(int(call['level']))] = str(path.resolve())
                        assert set(n1_solves) == {'1', '2'}
                sources[key] = dict(source_key=key, seed=seed, task=task, step=step, source_step=step,
                    position=position, archived_attempt=str(attempt.resolve()), receipt=str(receipt.resolve()),
                    witness=str(witness_path.resolve()), witness_sha256=witness_sha,
                    trajectory=str(trajectory_path.resolve()), native_solves=native_solves, n1_solves=n1_solves,
                    input_hash=digest(witness['input']), environment_hash=digest(witness['environment']),
                    native_steps=350, historical_success=int(row['success']),
                    input_is_prepared=False, independent_unit='task',
                    model_buffers_restore='frozen checkpoint; native action-free encoding/zero action cost; dynamic invariance gate required',
                    solver_init_restore='not required before native solve: init_action overwrites all candidates; dynamic initial/selected equality gate required')
                per_model[str(seed)][position] += 1
                native_sample_steps.append(step)
    write(ROOT / 'SOURCES.json', sources)
    write(ROOT / 'SOURCE_MANIFEST.json', manifest)
    write(ROOT / 'SOURCE_AUDIT.json', dict(updated=now(), phase='CPU_ONLY', passed=True,
        dynamic_recovery_passed=False, selected=len(sources), maximum=300,
        independent_tasks=len({s['task'] for s in sources.values()}),
        by_model=per_model, structural_missing=missing, technical_missing=[],
        source_step_summary=dict(min=min(native_sample_steps), max=max(native_sample_steps)),
        source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'), source_list_sha256=sha(ROOT/'SOURCES.json'),
        historical_source='E040 complete native B; eligibility before any new branch outcome',
        limits=['CPU source identity only; no fresh model forward, reset or environment action',
                'buffer invariance/native solve/renderer recovery require engineering validation',
                'late state coverage conditions on no success and source eligibility']))
    print('selected', len(sources), 'by_model', per_model, 'structural_missing', len(missing))


if __name__ == '__main__':
    import sys
    assert sys.argv[1:] == ['prepare']
    prepare()
