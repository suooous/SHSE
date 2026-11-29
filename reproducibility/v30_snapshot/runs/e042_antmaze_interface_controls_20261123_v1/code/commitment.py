"""Frozen historical policies plus two isolated interface replacements."""
import copy,time
import torch
from io_utils import cpu,digest
from legacy_commitment import Commitment as Historical

class Commitment(Historical):
    def __init__(self,policy,arm,job=None):
        if arm in ('A1','A2'):
            super().__init__(policy,'N1',job)
            self.arm=arm
        else:super().__init__(policy,arm,job)
        self.semantic_checks=[]

    def solve(self,info_dict,steps_taken,eval_budget):
        if self.arm not in ('A1','A2'):return super().solve(info_dict,steps_taken,eval_budget)
        assert int(steps_taken)==self.step
        self.entries={};self.branch='native';tick=time.monotonic()
        native=self.base_solve(info_dict,steps_taken,eval_budget)
        self.native_seconds+=time.monotonic()-tick
        entries=self.entries.copy();obs=self.encoded['pixels'];window=self.step-self.step%20
        generated=(all(l in entries for l in (1,2,3)) and entries[3]['horizon']>1 and entries[2]['horizon']==2 and entries[1]['horizon']==2)
        if generated:
            n=int(self.solver._level_plan_config(3).num_subgoals)
            upper=entries[3]['output']['predictions']['predicted_embed_0']
            generated=1+n<upper.shape[1]
            if generated:assert torch.equal(entries[2]['input']['goal_embed_0'],upper[:,1:1+n])
        ev=dict(physical_step=self.step,window_start=window,arm=self.arm,eligible=False,side_computed=False,side_restored=None,selected='native',reason='native',compute=[])
        if self.step%20==0:
            self.pending=None
            if generated and eval_budget-self.step>=20 and not self.success:
                self.pending=dict(created=self.step,deadline=self.step+20)
                ev.update(eligible=True,reason='created',deadline=self.step+20)
        elif self.step%20==10:
            old=self.pending;self.pending=None
            if old is not None and generated and not self.success:
                assert old['created']==window and old['deadline']==self.step+10
                ev.update(eligible=True,deadline=old['deadline'])
                before=self.state_digest();state=self.capture();tick=time.monotonic();self.branch='side'
                try:
                    low_info=cpu(entries[1]['input'])
                    if self.arm=='A1':
                        assert self.solver._level_plan_config(2).horizon_one_goal_cost_space=='upper'
                        low_info.pop('goal_action',None)
                        low_info.update(goal_embed_0=cpu(self.encoded['goal']['embed_2']),goal_embed_0_level=2,goal_embed_0_in_upper_space=True,dense_upper_goal_projection=True)
                        assert torch.equal(low_info['goal_embed_0'],cpu(self.encoded['goal']['embed_2']))
                        ev.update(target_source='true_task_goal_embed2',goal_level=2,dense=True,side_levels=[1],target_hash=digest(low_info['goal_embed_0']))
                        # Engineering-only independent construction from wrapper skip rule;
                        # candidate initialization and actions must agree from same state.
                        if self.job['phase']=='engineering':
                            oracle=cpu(info_dict);oracle.pop('goal_action',None)
                            oracle.update(embed_0=cpu(obs['embed_1']),action_cost_weight=self.solver._level_plan_config(1).action_cost_weight,
                                goal_embed_0=cpu(self.encoded['goal']['embed_2']),goal_embed_0_level=2,goal_embed_0_in_upper_space=True,dense_upper_goal_projection=True)
                            for key in oracle:assert digest(oracle[key])==digest(low_info[key]),('skip input',key)
                            assert set(oracle)==set(low_info),('skip keys',set(oracle)^set(low_info))
                        side=self.solver.level_solvers[1].solve(info_dict=low_info,planning_horizon=entries[1]['horizon'],steps_taken=steps_taken,eval_budget=eval_budget)
                        side_initial=cpu(self.solver.level_solvers[1].init)
                        ev['compute']=[copy.deepcopy(self.entries[1]['record'])]
                        if self.job['phase']=='engineering':
                            self.restore(state)
                            other=self.solver.level_solvers[1].solve(info_dict=oracle,planning_horizon=entries[1]['horizon'],steps_taken=steps_taken,eval_budget=eval_budget)
                            assert torch.equal(side_initial,cpu(self.solver.level_solvers[1].init))
                            assert digest(side)==digest(other),'skip oracle actions/predictions differ'
                            self.semantic_checks.append(dict(kind='A1_skip_oracle',step=self.step,passed=True))
                    else:
                        waypoint=cpu(entries[2]['output']['predictions']['predicted_embed_0'][:,1:2])
                        mid_info=cpu(entries[2]['input']);mid_info.pop('goal_action',None)
                        mid_info.update(goal_embed_0=waypoint,goal_embed_0_level=2,goal_embed_0_in_upper_space=False,dense_upper_goal_projection=False,cost_last_n=1)
                        assert waypoint.shape==obs['embed_2'].shape
                        assert self.solver.level_models[1].temporal_stride*self.solver._level_plan_config(1).action_block==10
                        mid=self.solver.level_solvers[2].solve(info_dict=mid_info,planning_horizon=1,steps_taken=steps_taken,eval_budget=eval_budget)
                        mid_entry=copy.deepcopy(self.entries[2])
                        low_info.update(goal_embed_0=cpu(mid['predictions']['predicted_embed_0'][:,1:2]),goal_action=cpu(mid['actions'][:,:1]),goal_embed_0_level=2,goal_embed_0_in_upper_space=True,dense_upper_goal_projection=False)
                        side=self.solver.level_solvers[1].solve(info_dict=low_info,planning_horizon=2,steps_taken=steps_taken,eval_budget=eval_budget)
                        ev.update(target_source='current_native_L2_prediction_index1',target_hash=digest(waypoint),target=waypoint,target_absolute_step=self.step+10,goal_level=2,dense=False,side_levels=[2,1],side_horizon=1,native_waypoint_hash=digest(entries[2]['output']['predictions']['predicted_embed_0'][:,1:2]))
                        ev['compute']=[mid_entry['record'],copy.deepcopy(self.entries[1]['record'])]
                    ev.update(low_goal_hash=digest(low_info['goal_embed_0']),native_goal_hash=digest(entries[2]['input']['goal_embed_0']))
                finally:
                    self.side_seconds+=time.monotonic()-tick;self.restore(state);self.branch='native'
                assert before==self.state_digest(),'side search changed native state'
                self.side_calls+=1;ev.update(side_computed=True,side_restored=True,selected='hold',reason='interface_replace',restore_digest=before)
                native={'actions':side['actions']}
        self.events.append(ev)
        return native
