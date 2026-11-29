"""Isolated latent planning, candidate generation and counted compute ledger."""
import time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from subgoal_phase1 import cpu, support, digest
from subgoal_measure import action_env, encode, execute, mse
from subgoal_phase3_engine import checked_restore


class Meter:
    """Count registered dense/attention FLOPs, not a claim of all hardware work."""
    def __enter__(self):
        torch.cuda.synchronize(); self.start = time.monotonic()
        self.mode = FlopCounterMode(display=False)
        self.mode.__enter__()
        return self

    def __exit__(self, *args):
        self.mode.__exit__(*args)
        torch.cuda.synchronize()
        self.record = dict(counted_flops=int(self.mode.get_total_flops()), seconds=time.monotonic()-self.start,
            operators={str(k): int(v) for k, v in self.mode.get_flop_counts().get('Global', {}).items()})


def isolated_info(z, goal, horizon):
    # JEPA rollout reads pixels ONLY for temporal length when embed_0 is present.
    # Identical dummy tensor in all arms: no physical observation/history can leak to B.
    return dict(pixels=torch.zeros(1, 1, 3, 64, 64), embed_0=cpu(z), goal_embed_0=cpu(goal),
                goal_embed_0_level=2, goal_embed_0_in_upper_space=True,
                dense_upper_goal_projection=(horizon == 1), action_cost_weight=0.0,
                cost_last_n=1, intermediate_cost_weight=1.0)


def cost_info(s, info, n):
    return s._expand_info_dict_for_samples(info, 0, 1, n)


def score(p, info, actions):
    s = p.solver.level_solvers[1]
    a = actions.to(s.device).unsqueeze(0)
    expanded = cost_info(s, info, len(actions))
    with torch.no_grad():
        rolled = s.model.rollout(expanded, a)['predicted_embed_0']
        projected, _ = s.model._project_to_goal_space(rolled, None, use_upper_space=True,
                        dense=info['dense_upper_goal_projection'], goal_level=2)
        endpoint = projected[0, :, -1]
        costs = (endpoint - info['goal_embed_0'].to(endpoint.device).reshape(1, -1)).square().mean(-1)
    return cpu(costs), cpu(endpoint), cpu(rolled[0])


def optimize(p, info, horizon, iterations, seed, warm=None):
    s = p.solver.level_solvers[1]
    s.torch_gen.manual_seed(seed)
    with Meter() as meter:
        with torch.no_grad():
            s.init_action(actions=warm, planning_horizon=horizon)
        initial_hash = digest(s.init)
        param = s.init.detach().clone().requires_grad_(True)
        optimizer = s.optimizer_cls([param], **s.optimizer_kwargs)
        expanded = cost_info(s, info, s.num_samples)
        bounds = s._get_action_clip_bounds()
        for _ in range(iterations):
            costs = s.model.get_cost(expanded.copy(), param)
            costs.sum().backward()
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            if bounds is not None:
                with torch.no_grad():
                    lo, hi = bounds
                    param.clamp_(min=lo.view(1, 1, 1, -1), max=hi.view(1, 1, 1, -1))
        actions = cpu(param[0])
        costs, endpoints, rollouts = score(p, info, actions)
    assert torch.isfinite(costs).all() and torch.isfinite(actions).all()
    return dict(actions=actions, costs=costs, endpoints=endpoints, rollouts=rollouts,
                initial_hash=initial_hash, compute=dict(**meter.record, iterations=iterations,
                    forward_batches=iterations+1, backward_batches=iterations,
                    candidates=s.num_samples, horizon=horizon), seed=seed)


def candidates(p, info, iterations, seed, warm, perturb=.15):
    trials = [optimize(p, info, 1, iterations, seed, warm),
              optimize(p, info, 1, iterations, seed+1, None)]
    retained, kinds, seen = [], [], set()
    for j, trial in enumerate(trials):
        for i in torch.argsort(trial['costs']).tolist():
            a = trial['actions'][i]; h = digest(a)
            if h in seen:
                continue
            seen.add(h); retained.append(a); kinds.append('low_cost' if j == 0 else 'restart')
            if kinds.count(kinds[-1]) == 4:
                break
    assert len(retained) == 8, 'Insufficient distinct optimized candidates'
    gen = torch.Generator().manual_seed(seed+2)
    best = trials[0]['actions'][int(trials[0]['costs'].argmin())]
    for _ in range(4):
        a = best + perturb*torch.randn(best.shape, generator=gen)
        assert digest(a) not in seen
        seen.add(digest(a)); retained.append(a); kinds.append('perturb')
    actions = torch.stack(retained)
    with Meter() as meter:
        costs, endpoints, rollouts = score(p, info, actions)
    return dict(actions=actions, model_costs=costs, endpoints=endpoints, rollouts=rollouts,
                kinds=kinds, trials=trials, scoring_compute=meter.record,
                counted_flops=sum(t['compute']['counted_flops'] for t in trials)+meter.record['counted_flops'],
                initial_hashes=[t['initial_hash'] for t in trials], info_hash=digest(info['embed_0']))


def features(p, info, candidate):
    # All inputs are available before executing a candidate. No labels/realized states.
    actions = candidate['actions']
    n = len(actions)
    raw = np.stack([action_env(p, a.unsqueeze(0)) for a in actions])
    clipped = np.clip(raw, -1, 1)
    excess = np.abs(raw-clipped)
    summary = np.stack([np.mean(raw, (1,2)), np.std(raw, (1,2)), np.max(np.abs(raw), (1,2)),
        np.mean(np.abs(np.diff(raw, axis=1)), (1,2)), np.mean(excess, (1,2)),
        np.max(excess, (1,2)), np.mean(excess>0, (1,2))], 1)
    z = info['embed_0'].reshape(1,-1).expand(n,-1)
    g = info['goal_embed_0'].reshape(1,-1).expand(n,-1)
    end = candidate['endpoints'].reshape(n,-1)
    return torch.cat([z, g, end, end-g, candidate['model_costs'][:,None], torch.tensor(summary).float()], 1)


def capture(world, p):
    return dict(environment=support.env_capture(world), rng=support.rng_capture(p))


def run_candidate(world, p, saved, info, actions):
    checked_restore(world, p, saved)
    raw = action_env(p, actions.unsqueeze(0))
    clipped = np.clip(raw, -1, 1)
    start = support.raw_state(world)[1]
    execution = execute(world, raw)
    with torch.no_grad():
        actual = encode(p, world.infos)[2]
        pred, end, _ = score(p, info, actions.unsqueeze(0))
        norm = p.process['action'].transform(clipped).reshape(1,-1,40)
        clipcost, clipend, _ = score(p, info, torch.from_numpy(norm).float())
    assert len(raw) in (5, 10)
    return dict(actual=actual, actual_mse=mse(actual, info['goal_embed_0']),
        raw_actions=raw, clipped_actions=clipped, sent_actions=execution['actions'],
        start_state=start, execution=execution, raw_model_prediction=end, clipped_model_prediction=clipend,
        raw_model_mse=float(pred[0]), clipped_model_mse=float(clipcost[0]),
        terminated=bool(execution['done'].any()), steps=len(raw))


def common_prefix(world, p, payload, iterations=30):
    saved = payload['snapshot']; row = payload['selection']
    checked_restore(world, p, saved)
    target = cpu(payload['initial_info']['goal_embed_0'])
    # Re-encode actual starting observation; count conditioning work, not stored embeddings.
    with Meter() as meter:
        with torch.no_grad():
            enc = encode(p, world.infos)
    info = isolated_info(enc[1], target, 2)
    seed = 20261025 + row['seed']*10000 + row['task']*100 + row['slot']*10
    plan = optimize(p, info, 2, iterations, seed)
    idx = int(plan['costs'].argmin())
    actions = plan['actions'][idx]
    predicted_z5 = plan['rollouts'][idx, 1:2].unsqueeze(0).clone()
    # Freeze B's full allowed context BEFORE any physical action is executed.
    b_info = isolated_info(predicted_z5, target, 1)
    b_hash = digest(b_info['embed_0'])
    first = execute(world, action_env(p, actions[:1].unsqueeze(0)))
    mid = capture(world, p)
    with Meter() as feedback_meter:
        with torch.no_grad():
            midenc = encode(p, world.infos)
    c_info = isolated_info(midenc[1], target, 1)
    assert digest(b_info['embed_0']) == b_hash
    return dict(initial_info=info, b_info=b_info, c_info=c_info, initial_plan=plan,
        chosen_actions=actions, prefix=first, mid_snapshot=mid, seed=seed,
        start_mse=mse(enc[2], target), state_error=mse(predicted_z5, midenc[1]),
        initial_encoding_compute=meter.record, feedback_encoding_compute=feedback_meter.record,
        predicted_z5_saved_before_execution=True, b_context_hash=b_hash)


def close_world(world):
    raw = world.envs.unwrapped.envs[0].unwrapped
    if raw.custom_renderer is not None:
        raw.custom_renderer.close(); raw.custom_renderer=None
    world.close()
