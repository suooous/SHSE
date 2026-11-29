"""E049 fixed-g3 SHSE schedule: native, alternating midpoint, or every boundary.

All arms retain the same native full-chain solve at every 10-step boundary.
ALWAYS changes which computed actions are executed, not the upper cadence or cost.
"""
import copy
import random
import time

import numpy as np
import torch

from io_utils import cpu, digest


class Interface:
    def __init__(self, policy, job):
        self.policy, self.solver, self.job = policy, policy.solver, job
        self.arm = job['arm']
        assert self.arm in ('B', 'ALT', 'ALWAYS')
        self.events, self.entries, self.calls = [], {}, []
        self.step, self.success, self.branch = 0, False, 'native'
        self.pending = None
        self.side_calls = 0
        self.native_seconds = self.side_seconds = 0.
        self.original_action = policy.get_action
        self.base_solve = self.solver.solve
        for level, solver in self.solver.level_solvers.items():
            original = solver.solve

            def child(*args, _s=solver, _old=original, **kwargs):
                info = args[0] if args else kwargs['info_dict']
                value = _old(*args, **kwargs)
                self.entries[_s.level] = dict(input=cpu(info), output=cpu(value),
                    horizon=kwargs.get('planning_horizon'),
                    record=copy.deepcopy(_s.solve_records[-1]))
                self.calls.append(dict(physical_step=self.step, branch=self.branch,
                    level=_s.level, record=copy.deepcopy(_s.solve_records[-1])))
                return value
            solver.solve = child
        self.solver.solve = self.solve

    def capture(self):
        solvers = {}
        for level, solver in self.solver.level_solvers.items():
            ref = getattr(solver, 'init', None)
            solvers[level] = dict(rng=solver.torch_gen.get_state().clone(),
                init_ref=ref, init_value=None if ref is None else ref.detach().clone(),
                records=list(solver.solve_records), config=solver._config)
        return dict(solvers=solvers, buffers=[{name: value.detach().clone()
            for name, value in model.named_buffers()} for model in self.solver.level_models],
            python=random.getstate(), numpy=np.random.get_state(),
            torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all())

    def restore(self, state):
        for level, entry in state['solvers'].items():
            solver = self.solver.level_solvers[level]
            solver.torch_gen.set_state(entry['rng'])
            if entry['init_ref'] is None:
                if hasattr(solver, 'init'):
                    delattr(solver, 'init')
            else:
                solver.init = entry['init_ref']
                with torch.no_grad():
                    solver.init.copy_(entry['init_value'])
            solver.solve_records[:] = entry['records']
            solver._config = entry['config']
        with torch.no_grad():
            for model, entries in zip(self.solver.level_models, state['buffers']):
                for name, value in model.named_buffers():
                    value.copy_(entries[name])
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch_cpu'])
        torch.cuda.set_rng_state_all(state['torch_cuda'])

    def state_digest(self):
        state = self.capture()
        for entry in state['solvers'].values():
            del entry['init_ref']
            entry['config'] = vars(entry['config'])
        return digest(state)

    def generated(self, entries):
        if not (3 in entries and 2 in entries and 1 in entries
                and entries[3]['horizon'] > 1
                and entries[2]['horizon'] == entries[1]['horizon'] == 2):
            return False
        count = int(self.solver._level_plan_config(3).num_subgoals)
        assert count == 1, 'E049 fixed official num_subgoals=1'
        upper = entries[3]['output']['predictions']['predicted_embed_0']
        if 1 + count >= upper.shape[1]:
            return False
        assert torch.equal(entries[2]['input']['goal_embed_0'], upper[:, 1:1+count])
        return True

    def side(self, entries, window, steps_taken, eval_budget):
        before = self.state_digest()
        state = self.capture()
        tick = time.monotonic()
        event = dict(kind='midpoint', physical_step=self.step, eligible=True,
            window_start=window['created'], deadline=window['deadline'],
            target_nominal_step=window['deadline'], prediction_step=self.step+10,
            goal_hash=digest(window['goal']), committed_goal_hash=digest(window['goal']),
            target=cpu(window['goal']), selected='side', horizon=1,
            level=2, side_restored=False, schedule=self.arm,
            window_position='start' if self.step == window['created'] else 'midpoint',
            remaining_to_goal_deadline=window['deadline']-self.step,
            execution_steps=10, native_full_chain_retained=True)
        try:
            self.branch = 'midpoint'
            upper_info = cpu(entries[2]['input'])
            upper_info.update(goal_embed_0=window['goal'], goal_action=window['goal_action'],
                dense_upper_goal_projection=True, goal_embed_0_level=3,
                goal_embed_0_in_upper_space=True)
            upper = self.solver.level_solvers[2].solve(info_dict=upper_info,
                planning_horizon=1, steps_taken=steps_taken, eval_budget=eval_budget)
            lower_info = cpu(entries[1]['input'])
            lower_info.update(goal_embed_0=cpu(upper['predictions']['predicted_embed_0'][:, 1:2]),
                goal_action=cpu(upper['actions'][:, :1]),
                goal_embed_0_in_upper_space=True, goal_embed_0_level=2,
                dense_upper_goal_projection=False)
            lower = self.solver.level_solvers[1].solve(info_dict=lower_info,
                planning_horizon=2, steps_taken=steps_taken, eval_budget=eval_budget)
            assert upper['actions'].shape[1] == 1 and lower['actions'].shape[1] == 2
            event.update(output=cpu(lower), upper_output=cpu(upper),
                upper_input=cpu(upper_info), lower_input=cpu(lower_info),
                terminal_cost_last_n=self.solver.level_solvers[2]._config.cost_last_n,
                original_actions_hash=digest(entries[1]['output']['actions']),
                replacement_hash=digest(lower['actions']),
                changed_action=digest(entries[1]['output']['actions']) != digest(lower['actions']),
                initial_l2_rng_hash=digest(state['solvers'][2]['rng']),
                initial_l1_rng_hash=digest(state['solvers'][1]['rng']),
                compute=[copy.deepcopy(self.entries[level]['record']) for level in (2, 1)])
        finally:
            self.side_seconds += time.monotonic()-tick
            self.restore(state)
            self.branch = 'native'
            event['side_restored'] = self.state_digest() == before
            assert event['side_restored'], 'side changed persistent native planner state'
            self.events.append(event)
        self.side_calls += 1
        return {'actions': lower['actions']}

    def solve(self, info_dict, steps_taken, eval_budget):
        assert int(steps_taken) == self.step
        self.entries = {}
        self.branch = 'native'
        tick = time.monotonic()
        result = self.base_solve(info_dict, steps_taken, eval_budget)
        self.native_seconds += time.monotonic()-tick
        entries = self.entries.copy()
        window_start = self.step-self.step%20
        legal = self.generated(entries) and not self.success
        at_start = self.step%20 == 0
        at_midpoint = self.step%20 == 10
        event = dict(kind='native', physical_step=self.step, schedule=self.arm,
            eligible=False, selected='native', window_start=window_start,
            deadline=window_start+20, reason='anchor_skip_terminal_or_no_window',
            native_goal_hash=digest(entries[2]['input']['goal_embed_0']) if 2 in entries else None)
        if at_start:
            self.pending = None
            if legal and eval_budget-self.step >= 20:
                self.pending = dict(created=self.step, deadline=self.step+20,
                    goal=cpu(entries[2]['input']['goal_embed_0']),
                    goal_action=cpu(entries[2]['input'].get('goal_action')))
                event.update(eligible=True, reason='created',
                    goal_hash=digest(self.pending['goal']))
        elif at_midpoint:
            if self.pending is not None:
                assert self.pending['created'] == window_start
                assert self.pending['deadline'] == self.step+10
                event.update(eligible=bool(legal), reason='held_goal' if legal else 'native_terminal_or_skip',
                    goal_hash=digest(self.pending['goal']))
        else:
            assert not legal, 'unexpected legal native boundary outside ten-step schedule'
        self.events.append(event)
        window = self.pending
        if (window is not None and legal
                and (at_midpoint or (at_start and self.arm == 'ALWAYS'))
                and self.arm in ('ALT', 'ALWAYS')):
            result = self.side(entries, window, steps_taken, eval_budget)
        if at_midpoint:
            self.pending = None
        return result

    def get_action(self, info, **kwargs):
        self.step = int(self.policy._steps_taken)
        return self.original_action(info, **kwargs)
