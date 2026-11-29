"""Finite native subgoal commitment; side search cannot change native planner state."""
import copy,random,time
import numpy as np
import torch
from io_utils import cpu,digest


def decision(e,m):
    assert np.isfinite(e) and np.isfinite(m) and e>=0 and m>=0,'invalid feedback'
    return bool(e>m)


class Commitment:
    def __init__(self,policy,arm,job=None):
        assert arm in ('B','FIXED','FEEDBACK','N2','N1','O2','R1','P1')
        self.policy=policy;self.solver=policy.solver;self.arm=arm;self.job=job or {}
        self.events=[];self.step=0;self.success=False;self.branch='native';self.entries={}
        self.pending=None;self.native_seconds=0.;self.side_seconds=0.;self.side_calls=0
        self.decision_used=False;self.first_opportunity=None
        self.current_branch='native';self.encoded={};self.calls=[]
        self.base_solve=self.solver.solve
        enc=self.solver._encode_all_levels
        def encode(*a,**kw):
            v=enc(*a,**kw);key=kw.get('key',a[1] if len(a)>1 else 'pixels')
            self.encoded[key]=v
            return v
        self.solver._encode_all_levels=encode
        for level,s in self.solver.level_solvers.items():
            fn=s.solve
            def child(*a,_fn=fn,_s=s,**kw):
                info=a[0] if a else kw['info_dict'];h=kw.get('planning_horizon')
                out=_fn(*a,**kw)
                entry=dict(input=cpu(info),output=cpu(out),horizon=h,record=copy.deepcopy(_s.solve_records[-1]))
                self.entries[_s.level]=entry
                self.calls.append(dict(physical_step=self.step,branch=self.branch,level=_s.level,record=copy.deepcopy(_s.solve_records[-1])))
                return out
            s.solve=child
        self.solver.solve=self.solve

    def observe(self,step,success=False):self.step=int(step);self.success=bool(success)

    def capture(self):
        ss={}
        for l,s in self.solver.level_solvers.items():
            ss[l]=dict(rng=s.torch_gen.get_state().clone(),init=getattr(s,'init',None),
                init_value=None if not hasattr(s,'init') else s.init.detach().clone(),records=list(s.solve_records))
        buffers={name:b.detach().clone() for name,b in self.solver.level_models[0].named_buffers()}
        # Each level is a separate module, include all buffers/queues.
        buffers=[{name:b.detach().clone() for name,b in m.named_buffers()} for m in self.solver.level_models]
        return dict(solvers=ss,buffers=buffers,python=random.getstate(),numpy=np.random.get_state(),
            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

    def restore(self,state):
        for l,v in state['solvers'].items():
            s=self.solver.level_solvers[l];s.torch_gen.set_state(v['rng'])
            if v['init'] is None:
                if hasattr(s,'init'):delattr(s,'init')
            else:
                s.init=v['init']
                with torch.no_grad():s.init.copy_(v['init_value'])
            s.solve_records[:]=v['records']
        with torch.no_grad():
            for m,bs in zip(self.solver.level_models,state['buffers']):
                for name,b in m.named_buffers():b.copy_(bs[name])
        random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state_all(state['cuda'])

    def state_digest(self):
        return digest(dict(solvers={l:dict(rng=s.torch_gen.get_state(),init=None if not hasattr(s,'init') else s.init,
            records=[{k:v for k,v in r.items() if 'wall' not in k} for r in s.solve_records]) for l,s in self.solver.level_solvers.items()},
            buffers=[dict(m.named_buffers()) for m in self.solver.level_models],python=random.getstate(),numpy=np.random.get_state(),
            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))

    def solve(self,info_dict,steps_taken,eval_budget):
        assert int(steps_taken)==self.step
        self.entries={};self.branch='native';tick=time.monotonic()
        native=self.base_solve(info_dict,steps_taken,eval_budget)
        self.native_seconds+=time.monotonic()-tick
        entries=self.entries.copy();obs=self.encoded['pixels'];window=self.step-self.step%20
        ev=dict(physical_step=self.step,window_start=window,deadline=window+20,arm=self.arm,eligible=False,
            side_computed=False,side_restored=None,selected='native',e=None,m=None,release=None,reason='native',
            native_goal_hash=digest(entries[2]['input']['goal_embed_0']) if 2 in entries else None,
            committed_goal_hash=None,branch='native',compute=[])
        generated=(3 in entries and 2 in entries and 1 in entries and entries[3]['horizon']>1 and entries[2]['horizon']==2 and entries[1]['horizon']==2)
        if generated:
            # Explicit anchor classification from hierarchy's shape semantics.
            n=int(self.solver._level_plan_config(3).num_subgoals)
            upper=entries[3]['output']['predictions']['predicted_embed_0']
            generated=(1+n<upper.shape[1])
            if generated:assert torch.equal(entries[2]['input']['goal_embed_0'],upper[:,1:1+n])
        if self.step%20==0:
            self.pending=None
            if generated and eval_budget-self.step>=20 and not self.success:
                one=entries[1];pred=one['output']['predictions']['predicted_embed_0'].to(next(self.solver.level_models[0].parameters()).device).unsqueeze(1)
                with torch.no_grad():
                    zh,_=self.solver.level_solvers[1].model._project_to_goal_space(pred,None,use_upper_space=True,dense=False,goal_level=2)
                assert zh.shape[-2]==2 and zh.shape[-1]==obs['embed_2'].shape[-1]
                self.pending=dict(created=self.step,deadline=self.step+20,goal=cpu(entries[2]['input']['goal_embed_0']),
                    goal_action=cpu(entries[2]['input'].get('goal_action')),z3=cpu(obs['embed_3']),z0=cpu(obs['embed_2']),zhat=cpu(zh[:,0,-1:]))
                ev.update(eligible=True,reason='created',committed_goal_hash=digest(self.pending['goal']),
                    z0=self.pending['z0'],zhat=self.pending['zhat'])
        elif self.step%20==10:
            old=self.pending;self.pending=None
            if old is not None and generated and not self.success:
                assert old['created']==window and old['deadline']==self.step+10
                z1=cpu(obs['embed_2']);e=float((z1-old['zhat']).square().mean());m=float((old['zhat']-old['z0']).square().mean())
                release=decision(e,m)
                ev.update(eligible=True,e=e,m=m,release=release,reason='feedback_release' if release else 'feedback_keep',
                    committed_goal_hash=digest(old['goal']),z0=old['z0'],zhat=old['zhat'],z1=z1,committed_goal=old['goal'])
                d0=float((old['z3']-old['goal']).square().mean());dt=float((cpu(obs['embed_3'])-old['goal']).square().mean())
                ev.update(old_goal_distance_start=d0,old_goal_distance_now=dt,no_progress=dt>=d0,decision_used_before=self.decision_used,old_goal_z_start=old['z3'],old_goal_z_now=cpu(obs['embed_3']))
                opportunity=release and not self.decision_used
                if self.job.get('force_gate') is not None and not self.decision_used:
                    assert self.job['phase']=='engineering';opportunity=True;ev['forced_opportunity']=True
                if opportunity:
                    self.decision_used=True;self.first_opportunity=self.step
                ev.update(first_opportunity=self.first_opportunity,opportunity=opportunity,decision_used_after=self.decision_used)
                before=self.state_digest();state=self.capture();tick=time.monotonic();self.branch='side'
                try:
                    horizon=2 if self.arm in ('N2','O2') else 1
                    target_new=self.arm in ('N2','N1')
                    upper_info=cpu(entries[2]['input'])
                    if not target_new:upper_info.update(goal_embed_0=old['goal'],goal_action=old['goal_action'])
                    if horizon==1:upper_info.update(dense_upper_goal_projection=True,goal_embed_0_level=3,goal_embed_0_in_upper_space=True)
                    mid=self.solver.level_solvers[2].solve(info_dict=upper_info,planning_horizon=horizon,steps_taken=steps_taken,eval_budget=eval_budget)
                    low_info=cpu(entries[1]['input']);low_info.update(goal_embed_0=cpu(mid['predictions']['predicted_embed_0'][:,1:2]),
                        goal_action=cpu(mid['actions'][:,:1]),goal_embed_0_in_upper_space=True,goal_embed_0_level=2,dense_upper_goal_projection=False)
                    side=self.solver.level_solvers[1].solve(info_dict=low_info,planning_horizon=2,steps_taken=steps_taken,eval_budget=eval_budget)
                    ev.update(side_goal_hash=digest(upper_info['goal_embed_0']),side_target='new' if target_new else 'old',side_horizon=horizon)
                    ev['compute']=[copy.deepcopy(self.entries[l]['record']) for l in (2,1)]
                    assert self.entries[2]['horizon']==horizon and self.entries[1]['horizon']==2
                finally:
                    self.side_seconds+=time.monotonic()-tick;self.restore(state);self.branch='native'
                assert before==self.state_digest(),'side search changed native state'
                self.side_calls+=1;ev.update(side_computed=True,side_restored=True)
                hold=self.arm in ('FIXED','N2','N1','O2') or (self.arm=='FEEDBACK' and not release)
                if self.arm in ('R1','P1'):
                    chosen_release=opportunity and (self.arm=='R1' or dt>=d0)
                    if self.job.get('force_gate') is not None:
                        assert self.job['phase']=='engineering'
                        chosen_release=opportunity and self.job['force_gate']=='release'
                    hold=not chosen_release
                    ev['chosen_release']=chosen_release
                if self.job.get('force_gate') is not None and self.arm=='FEEDBACK':
                    assert self.job['phase']=='engineering';hold=self.job['force_gate']=='hold';ev['forced_engineering']=self.job['force_gate']
                if hold:native={'actions':side['actions']};ev.update(selected='hold',branch='side')
            elif old is not None:ev['reason']='native_terminal_or_skip'
        self.events.append(ev)
        return native
