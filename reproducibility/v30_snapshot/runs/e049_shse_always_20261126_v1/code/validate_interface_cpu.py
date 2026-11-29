"""CPU fake-world contract tests. No checkpoint, GPU, or simulator is used."""
import copy
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from interface import Interface
from io_utils import ROOT, digest, now, write


@dataclass
class Config:
    num_subgoals: int = 1
    cost_last_n: int = 1


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.register_buffer('queue', torch.zeros(1))


class Solver:
    def __init__(self, level):
        self.level = level
        self.torch_gen = torch.Generator().manual_seed(100+level)
        self._config = Config()
        self.solve_records = []
        self.init = torch.nn.Parameter(torch.zeros(1))
        self.side_seen = []

    def solve(self, info_dict, planning_horizon, steps_taken, eval_budget):
        # Mimic deterministic native RNG and parameter mutation; side must restore both.
        width = 40 if self.level == 1 else 4
        torch.rand(1, generator=self.torch_gen)
        random.random(); np.random.rand(); torch.rand(1)
        self.init = torch.nn.Parameter(torch.full((1,100,planning_horizon,width), float(steps_taken+1)))
        record = dict(level=self.level, horizon=planning_horizon, n_iters=[31], num_samples=100)
        self.solve_records.append(record)
        base = float(steps_taken+self.level)
        predictions = torch.full((1,planning_horizon+1,8), base)
        predictions[:,0] = 0
        if self.level == 3:
            predictions[:,1] = float(1000+steps_taken)
        actions = torch.full((1,planning_horizon,width), base)
        self.side_seen.append((steps_taken, planning_horizon, copy.deepcopy(info_dict)))
        return dict(actions=actions,predictions={'predicted_embed_0':predictions})


class Hierarchy:
    def __init__(self):
        self.level_solvers = {level:Solver(level) for level in (1,2,3)}
        self.level_models = [Model() for _ in (1,2,3)]
        self.cfg = Config()
        self.skip = False

    def _level_plan_config(self,level):
        return self.cfg

    def solve(self, info_dict, steps_taken, eval_budget):
        if self.skip:
            return self.level_solvers[1].solve(info_dict=dict(goal_embed_0=torch.zeros(1,1,8)),planning_horizon=1,steps_taken=steps_taken,eval_budget=eval_budget)
        top = self.level_solvers[3].solve(info_dict=dict(goal_embed_0=torch.zeros(1,1,8)),planning_horizon=3,steps_taken=steps_taken,eval_budget=eval_budget)
        mid = self.level_solvers[2].solve(info_dict=dict(goal_embed_0=top['predictions']['predicted_embed_0'][:,1:2],
            goal_action=top['actions'][:,:1]),planning_horizon=2,steps_taken=steps_taken,eval_budget=eval_budget)
        low = self.level_solvers[1].solve(info_dict=dict(goal_embed_0=mid['predictions']['predicted_embed_0'][:,1:2]),planning_horizon=2,steps_taken=steps_taken,eval_budget=eval_budget)
        return low


class Policy:
    def __init__(self):
        self.solver = Hierarchy()
        self._steps_taken = 0
        self.eval_budget = 350

    def get_action(self, info, **kwargs):
        return self.solver.solve(info,self._steps_taken,self.eval_budget)


def scenario(arm):
    random.seed(70); np.random.seed(70); torch.manual_seed(70)
    policy = Policy(); wrapped = Interface(policy,dict(arm=arm))
    hashes = []
    for step in (0,10,20,30):
        policy._steps_taken=step
        wrapped.get_action({})
        hashes.append(wrapped.state_digest())
    side=[e for e in wrapped.events if e['kind']=='midpoint']
    expected={'B':[], 'ALT':[10,30], 'ALWAYS':[0,10,20,30]}[arm]
    assert [e['physical_step'] for e in side] == expected
    assert all(e['side_restored'] for e in side)
    for event in side:
        assert event['target_nominal_step']==event['window_start']+20
        assert event['prediction_step']==event['physical_step']+10
        assert event['output']['actions'].shape==(1,2,40)
    if arm=='ALWAYS':
        assert side[0]['goal_hash']==side[1]['goal_hash']
        assert side[2]['goal_hash']==side[3]['goal_hash']
        assert side[0]['goal_hash']!=side[2]['goal_hash']
    # Native side effects can match across arms because all extra chains restore exactly.
    return policy,wrapped,hashes


def main():
    b,gb,hb=scenario('B');a,ga,ha=scenario('ALT');w,gw,hw=scenario('ALWAYS')
    assert hb==ha==hw, 'extra chain polluted persistent native state/RNG'
    # When native upper chain is absent/anchored, old window cannot force side solve.
    p=Policy();g=Interface(p,dict(arm='ALWAYS'));p._steps_taken=0;g.get_action({})
    p.solver.skip=True;p._steps_taken=10;g.get_action({})
    assert [e['physical_step'] for e in g.events if e['kind']=='midpoint']==[0]
    assert g.pending is None
    # No intervention after success or without a full20-step window at creation.
    p=Policy();g=Interface(p,dict(arm='ALWAYS'));g.success=True;g.get_action({})
    assert g.side_calls==0
    p=Policy();g=Interface(p,dict(arm='ALWAYS'));p._steps_taken=340;g.get_action({})
    assert g.side_calls==0 and g.pending is None
    # Exceptions from new side solve still restore planner state and record the event.
    p=Policy();g=Interface(p,dict(arm='ALWAYS'));ordinary=g.base_solve
    def base_then_break(*args,**kwargs):
        value=ordinary(*args,**kwargs)
        original=p.solver.level_solvers[2].solve
        def broken(*args,**kwargs):
            p.solver.level_solvers[2].torch_gen.manual_seed(999)
            raise RuntimeError('CPU injected side failure')
        p.solver.level_solvers[2].solve=broken
        g.expected=g.state_digest()
        return value
    g.base_solve=base_then_break
    try:g.get_action({})
    except RuntimeError as exc:assert str(exc)=='CPU injected side failure'
    else:raise AssertionError('expected injection failure')
    assert g.state_digest()==g.expected and g.events[-1]['side_restored']
    result=dict(updated=now(),passed=True,scope='CPU fake planner only; not dynamic model/environment gate',
        B_side_steps=[],ALT_side_steps=[10,30],ALWAYS_side_steps=[0,10,20,30],
        pending_goal_constant_within20=True,post_native_persistent_rng_config_state_equal=True,
        skip_success_tail_fallback=True,side_exception_restoration=True,
        new_model_calls=0,new_environment_steps=0)
    write(ROOT/'CPU_INTERFACE_VALIDATION.json',result)
    print(result)


if __name__=='__main__':main()
