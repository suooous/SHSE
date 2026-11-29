"""Passive GD tracing plus explicit continuation of the exact retained AdamW state."""
import copy
import time
import numpy as np
import torch
from io_utils import cpu, save, digest


class Probe:
    def __init__(self, policy, attempt, progress=None):
        self.policy = policy
        self.attempt = attempt
        self.progress = progress or (lambda: None)
        self.entries = {}
        self.calls = []
        self.branch = 'native'
        self.step = 0
        self.forced_initial = {}
        for level, solver in policy.solver.level_solvers.items():
            self._install(level, solver)

    def _install(self, level, solver):
        original_solve = solver.solve
        original_init = solver.init_action
        original_cost = solver.model.get_cost
        original_optimizer = solver.optimizer_cls
        active = {}
        solver._e046_untraced_get_cost = original_cost

        def init(*args, **kwargs):
            result = original_init(*args, **kwargs)
            forced = self.forced_initial.pop(level, None)
            if forced is not None:
                assert forced.shape == solver.init.shape
                with torch.no_grad():
                    solver.init.copy_(forced.to(solver.device))
            active['initial'] = cpu(solver.init)
            return result

        def factory(parameters, **kwargs):
            parameters = list(parameters)
            optimizer = original_optimizer(parameters, **kwargs)
            active['_optimizer'] = optimizer
            active['_parameter'] = parameters[0]
            gradients = active['gradients']
            parameters[0].register_hook(lambda g, gradients=gradients: gradients.append(dict(
                norm=float(g.norm().detach()), max_abs=float(g.abs().max().detach()))))
            return optimizer

        def cost(info, candidates):
            out = original_cost(info, candidates)
            assert bool(torch.isfinite(out).all()), 'non-finite cost'
            if torch.is_grad_enabled():
                iteration = len(active['costs'])
                active['costs'].append(cpu(out))
                if iteration in (0, 1, 5, 10, 20, 40):
                    active['snapshots'][iteration] = cpu(candidates)
                if iteration % 10 == 0:
                    self.progress()
            else:
                active['final'] = cpu(candidates)
                active['final_costs'] = cpu(out)
            return out

        def solve(*args, **kwargs):
            active.clear()
            info = args[0] if args else kwargs['info_dict']
            active.update(level=level, branch=self.branch, physical_step=self.step,
                          input=cpu(info), horizon=kwargs.get('planning_horizon'),
                          costs=[], gradients=[], snapshots={})
            started = time.monotonic()
            output = original_solve(*args, **kwargs)
            active.update(output=cpu(output), record=copy.deepcopy(solver.solve_records[-1]),
                          seconds=time.monotonic()-started)
            active['snapshots']['last'] = active['final']
            # The references retain precisely the optimizer and parameter used in this solve.
            entry = {k: v for k, v in active.items()}
            serial = {k: v for k, v in entry.items() if not k.startswith('_')}
            call_id = len(self.calls) + 1
            serial['call_id'] = call_id
            save(self.attempt/'solves'/f'{call_id:04d}.pt', serial)
            self.calls.append({k: v for k, v in serial.items()
                               if k in ('call_id', 'level', 'branch', 'physical_step', 'record', 'seconds')})
            self.entries[level] = entry
            return output

        solver.init_action = init
        solver.optimizer_cls = factory
        solver.model.get_cost = cost
        solver.solve = solve

    def continuation(self, entry, extra_updates=90):
        """Continue original parameter/optimizer, retaining best complete candidate seen."""
        solver = self.policy.solver.level_solvers[2]
        parameter = entry['_parameter']
        optimizer = entry['_optimizer']
        assert parameter.shape[0] == 1 and solver.action_noise == 0
        assert len(entry['costs']) == entry['record']['n_iters'][0]
        bounds = solver._get_action_clip_bounds()
        infos = solver._expand_info_dict_for_samples(entry['input'], 0, 1, solver.num_samples)
        infos.update(cost_last_n=int(solver._config.cost_last_n),
                     intermediate_cost_weight=float(solver._config.intermediate_cost_weight))
        best_actions = entry['output']['actions'].to(parameter.device).clone()
        best_cost = float(entry['final_costs'].min())
        costs_history, snapshots, grads = [], {}, []
        started = time.monotonic()
        # Use the original model method so passive native-solve recorder is not overwritten.
        model_get_cost = solver._e046_untraced_get_cost
        for iteration in range(extra_updates):
            self.progress()
            costs = model_get_cost(infos.copy(), parameter)
            if iteration in (0, 1, 5, 10, 20, 40):
                snapshots[iteration] = cpu(parameter)
            costs_history.append(cpu(costs))
            costs.sum().backward()
            grads.append(dict(norm=float(parameter.grad.norm()), max_abs=float(parameter.grad.abs().max())))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                if bounds is not None:
                    parameter.clamp_(bounds[0].view(1,1,1,-1), bounds[1].view(1,1,1,-1))
                current = model_get_cost(infos.copy(), parameter)
                index = int(current[0].argmin())
                value = float(current[0,index])
                if value < best_cost:
                    best_cost = value
                    best_actions = parameter[:,index].detach().clone()
        output = dict(actions=cpu(best_actions), predictions=solver._rollout_final_actions(entry['input'], best_actions))
        final_check_infos = solver._expand_info_dict_for_samples(entry['input'], 0, 1, 1)
        final_check_infos.update(cost_last_n=int(solver._config.cost_last_n),
                                 intermediate_cost_weight=float(solver._config.intermediate_cost_weight))
        with torch.no_grad():
            coherent_cost = float(model_get_cost(final_check_infos, best_actions[:,None]).item())
        assert abs(coherent_cost-best_cost) <= 1e-4 * max(1., abs(best_cost)), 'best action/cost mismatch'
        trace = dict(source='exact original AdamW state continued', extra_updates=extra_updates,
                     original_updates=entry['record']['n_iters'][0], costs=costs_history,
                     snapshots=snapshots, gradients=grads, final=cpu(parameter),
                     optimizer_state=cpu(optimizer.state_dict()), output=cpu(output),
                     best_cost=best_cost, coherent_cost=coherent_cost,
                     seconds=time.monotonic()-started)
        save(self.attempt/'H2PLUS_OPTIMIZER.pt', trace)
        return output, trace


def expanded_cost(solver, info, actions, dense=True, gradient=False):
    expanded = solver._expand_info_dict_for_samples(info, 0, 1, actions.shape[1])
    expanded.update(cost_last_n=int(solver._config.cost_last_n),
                    intermediate_cost_weight=float(solver._config.intermediate_cost_weight),
                    dense_upper_goal_projection=bool(dense), goal_embed_0_level=3,
                    goal_embed_0_in_upper_space=True)
    x = actions.to(solver.device).detach().clone().requires_grad_(gradient)
    with torch.set_grad_enabled(gradient):
        cost = solver._e046_untraced_get_cost(expanded, x)
        grad = torch.autograd.grad(cost.sum(), x)[0] if gradient else None
    return cpu(cost), cpu(grad)
