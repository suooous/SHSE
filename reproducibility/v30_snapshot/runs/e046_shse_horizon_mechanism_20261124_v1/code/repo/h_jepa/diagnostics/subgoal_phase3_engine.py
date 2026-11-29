"""Fixed-goal search and execution branches; original planner files stay frozen."""
import copy
import time

import numpy as np
import torch

from subgoal_phase1 import cpu, digest, support
from subgoal_measure import (action_env, direct_prediction, encode, execute,
                            info_for, mse, projected, restore)
from subgoal_validate import equal


def checked_restore(world, p, saved):
    restore(world,p,saved)
    assert equal(support.env_capture(world),saved['environment']), 'Full context mismatch'
    assert equal(support.rng_capture(p),saved['rng']), 'Full RNG mismatch'


def capture_solve(p, level, info, horizon, fixed_iters=None):
    """Run the unchanged solver, optionally retain its live AdamW state."""
    s=p.solver.level_solvers[level]
    init_method=s.init_action;cost_method=s.model.get_cost;factory=s.optimizer_cls
    old_steps,old_patience=s.n_steps,s.early_stop_patience
    captured={};optimizer={}
    def initialize(*a,**kw):
        init_method(*a,**kw)
        captured['initial_candidates_hash']=digest(s.init)
    def cost(*a,**kw):
        out=cost_method(*a,**kw)
        if not torch.is_grad_enabled(): captured['final_costs']=cpu(out)
        return out
    def create(params,**kw):
        obj=factory(params,**kw);optimizer['value']=obj
        return obj
    s.init_action=initialize;s.model.get_cost=cost;s.optimizer_cls=create
    if fixed_iters is not None:
        s.n_steps=fixed_iters;s.early_stop_patience=0
    before=cpu(s.torch_gen.get_state())
    try:
        out=s.solve(info_dict=cpu(info),planning_horizon=horizon,steps_taken=0,
                    eval_budget=horizon*(5 if level==1 else 10))
        entry=dict(level=level,input=cpu(info),output=cpu(out),
            compute=copy.deepcopy(s.solve_records[-1]),rng_before=before,
            rng_after=cpu(s.torch_gen.get_state()),**captured)
    finally:
        s.init_action=init_method;s.model.get_cost=cost_method;s.optimizer_cls=factory
        s.n_steps=old_steps;s.early_stop_patience=old_patience
    return entry,optimizer['value']


def continue_optimization(p,level,entry,optimizer):
    """Extend A by its exact actual iteration count, keeping optimizer state."""
    s=p.solver.level_solvers[level]
    param=optimizer.param_groups[0]['params'][0]
    assert len(optimizer.param_groups)==1 and s.n_envs==1 and s.action_noise==0
    n=entry['compute']['n_iters'][0]
    before=cpu(s.torch_gen.get_state())
    expanded=s._expand_info_dict_for_samples(cpu(entry['input']),0,1,s.num_samples)
    expanded['cost_last_n']=s._config.cost_last_n
    expanded['intermediate_cost_weight']=s._config.intermediate_cost_weight
    bounds=s._get_action_clip_bounds();started=time.monotonic()
    for _ in range(n):
        current=expanded.copy()
        cost=s.model.get_cost(current,param)
        for key in ('embed_0','goal_embed_0'):expanded.setdefault(key,current[key])
        cost.sum().backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        if bounds is not None:
            lo,hi=bounds
            with torch.no_grad():param.clamp_(min=lo.view(1,1,1,-1),max=hi.view(1,1,1,-1))
    with torch.no_grad():
        costs=s.model.get_cost(expanded.copy(),param)
        chosen=param[torch.arange(1,device=param.device),torch.argsort(costs,dim=1)[:,0]].detach().cpu()
        pred=s._rollout_final_actions(cpu(entry['input']),chosen)
    assert torch.equal(before,s.torch_gen.get_state()), 'Continuation must not initialize again'
    return dict(level=level,input=cpu(entry['input']),output=dict(actions=chosen,predictions=cpu(pred)),
        compute=dict(level=level,horizon=entry['compute']['horizon'],num_samples=s.num_samples,
            n_iters=[n],wall_clock=time.monotonic()-started),final_costs=cpu(costs),
        optimizer_continued=True,additional_iterations=n)


def search(p,level,info,horizon,branch):
    a,opt=capture_solve(p,level,info,horizon)
    trials=[a]
    if branch=='B':
        trials.append(continue_optimization(p,level,a,opt))
    elif branch=='C':
        # Independent next initialization, same 100-candidate batch shape and
        # exactly the same realized iteration count as A.
        other,_=capture_solve(p,level,info,horizon,fixed_iters=a['compute']['n_iters'][0])
        assert other['initial_candidates_hash']!=a['initial_candidates_hash']
        trials.append(other)
    del opt
    with torch.no_grad():
        predictions=[projected(p,level,t)[:,-1:] for t in trials]
        errors=[mse(z,info['goal_embed_0']) for z in predictions]
    selected=int(np.argmin(errors))
    result=cpu(trials[selected])
    result.update(trials=trials,selection_mses=errors,selected_trial=selected,
        retained_original=True,branch=branch,projected_prediction=predictions[selected])
    assert errors[selected]<=errors[0]
    if branch in ('B','C'):
        assert sum(t['compute']['n_iters'][0] for t in trials)==2*a['compute']['n_iters'][0]
    return result


def fresh_info(p,raw,level,target,horizon):
    with torch.no_grad():info=info_for(p,raw,level,target,level+1)
    # With temporal_window_size=1, the shorter remainder is represented by
    # dense endpoint projection. Otherwise a 5/10-step endpoint is dropped.
    if horizon==1:info['dense_upper_goal_projection']=True
    return info


def run_branch(world,p,saved,entries,level,target,branch,kind,baseline):
    started=time.monotonic();checked_restore(world,p,saved)
    start_info=cpu(world.infos);initial_integration,initial_state=support.raw_state(world)
    info=cpu(entries[level]['input']);info['goal_embed_0']=cpu(target)
    root=search(p,level,info,2,branch if branch in ('B','C') else 'A')
    root['offset']=0;root['remaining_steps']=10 if level==1 else 20
    plans=[root];executions=[]
    if kind=='generated':
        original=root['trials'][0]
        assert torch.equal(original['output']['actions'],entries[level]['output']['actions']), 'A action replay'
        assert original['initial_candidates_hash']==entries[level]['candidates_hash'], 'A candidate replay'
    initial_prediction=root['projected_prediction']
    deadline_prediction=initial_prediction
    if level==1:
        actions=action_env(p,root['output']['actions'])
        if branch=='D':
            executions.append(execute(world,actions[:5]))
            info2=fresh_info(p,world.infos,1,target,1)
            second=search(p,1,info2,1,'A');second.update(offset=5,remaining_steps=5)
            plans.append(second);deadline_prediction=second['projected_prediction']
            executions.append(execute(world,action_env(p,second['output']['actions'])))
        else:executions.append(execute(world,actions))
    else:
        low_info=cpu(entries[1]['input'])
        low_info['goal_embed_0']=root['output']['predictions']['predicted_embed_0'][:,1:2].clone()
        low=search(p,1,low_info,2,'A');low.update(offset=0,remaining_steps=10)
        plans.append(low)
        if kind=='generated' and root['selected_trial']==0:
            assert torch.equal(low['output']['actions'],entries[1]['output']['actions']), 'L3 first decomposition replay'
        if branch=='D':
            executions.append(execute(world,action_env(p,low['output']['actions'])))
            up_info=fresh_info(p,world.infos,2,target,1)
            upper2=search(p,2,up_info,1,'A');upper2.update(offset=10,remaining_steps=10)
            plans.append(upper2);deadline_prediction=upper2['projected_prediction']
            goal2=upper2['output']['predictions']['predicted_embed_0'][:,-1:]
            low2_info=fresh_info(p,world.infos,1,goal2,2)
        else:
            # The second decomposition is planned before executing either half.
            # No future observation or stored baseline future is supplied.
            low2_info=cpu(low_info)
            low2_info['goal_embed_0']=root['output']['predictions']['predicted_embed_0'][:,2:3].clone()
            low2_info['embed_0']=low['output']['predictions']['predicted_embed_0'][:,-1:].clone()
        low2=search(p,1,low2_info,2,'A');low2.update(offset=10,remaining_steps=10)
        plans.append(low2)
        if branch!='D':executions.append(execute(world,action_env(p,low['output']['actions'])))
        executions.append(execute(world,action_env(p,low2['output']['actions'])))
    actions=np.concatenate([x['actions'] for x in executions])
    states=np.concatenate([initial_state[None]]+[x['states'] for x in executions])
    integration=np.concatenate([initial_integration[None]]+[x['integration'] for x in executions])
    assert len(actions)==(10 if level==1 else 20)
    if kind=='generated' and branch=='A' and level==1:
        assert np.array_equal(actions,baseline['actions'][:10,0]), 'Original executed actions'
        assert np.array_equal(integration,baseline['integration'][:11]), 'Original physics'
    with torch.no_grad():
        actual=encode(p,world.infos)[level+1];start=encode(p,start_info)[level+1]
        action_pred=direct_prediction(p,start_info,actions,level+1,target)
        clipped_pred=direct_prediction(p,start_info,np.clip(actions,-1,1),level+1,target)
    q=states[:,3:7];q=q/np.linalg.norm(q,axis=1)[:,None]
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
    costs=[t['compute'] for plan in plans for t in plan['trials']]
    root_costs=[t['compute'] for t in root['trials']]
    metrics=dict(start_mse=mse(start,target),predicted_mse=mse(initial_prediction,target),
        actual_mse=mse(actual,target),model_reality_mse=mse(initial_prediction,actual),
        deadline_prediction_mse=mse(deadline_prediction,target),
        deadline_prediction_reality_mse=mse(deadline_prediction,actual),
        l1_action_prediction_mse=mse(action_pred,target),l1_action_reality_mse=mse(action_pred,actual),
        clipped_action_prediction_mse=mse(clipped_pred,target),clipped_action_reality_mse=mse(clipped_pred,actual),
        steps=len(actions),crosses_termination=bool(np.concatenate([x['done'] for x in executions]).any()),
        displacement_xy=float(np.linalg.norm(states[-1,:2]-states[0,:2])),
        path_length_xy=float(np.linalg.norm(np.diff(states[:,:2],axis=0),axis=1).sum()),
        height_min=float(states[:,2].min()),tilt_max_degrees=float(tilt.max()),
        action_outside_fraction=float((np.abs(actions)>1).mean()),
        root_iterations=sum(sum(c['n_iters']) for c in root_costs),
        total_iterations=sum(sum(c['n_iters']) for c in costs),
        candidate_iteration_products=sum(c['num_samples']*sum(c['n_iters']) for c in costs),
        solver_seconds=sum(c['wall_clock'] for c in costs),wall_seconds=time.monotonic()-started,
        root_original_mse=root['selection_mses'][0],root_selected_trial=root['selected_trial'])
    for key in ('predicted','actual'):
        metrics[key+'_start_ratio']=metrics[key+'_mse']/max(metrics['start_mse'],1e-12)
    assert np.isfinite(actions).all() and np.isfinite(states).all()
    assert all(np.isfinite(v) for v in metrics.values())
    return dict(metrics=metrics,target=cpu(target),start=start,actual=actual,
        prediction=initial_prediction,deadline_prediction=deadline_prediction,
        action_prediction=action_pred,clipped_prediction=clipped_pred,
        plans=plans,execution=executions,states=states,integration=integration,
        initial_info=start_info,actions=actions,rng_final=support.rng_capture(p))


def make_witness(world,p,saved,level,source):
    legal=np.clip(source['actions'],-1,1)
    executions=[];embeddings=[]
    for _ in range(3):
        checked_restore(world,p,saved)
        executions.append(execute(world,legal))
        with torch.no_grad():embeddings.append(encode(p,world.infos)[level+1])
    assert all(np.array_equal(x['integration'],executions[0]['integration']) for x in executions[1:])
    target=embeddings[0]
    with torch.no_grad():
        start=encode(p,saved['environment']['infos'])[level+1]
        pred=direct_prediction(p,saved['environment']['infos'],legal,level+1,target)
        # At L3, also encode the legal motor sequence into L2 macro-actions,
        # then evaluate that witness in the SAME interface model as the solver.
        interface_pred=pred;macro=None;inside=True
        if level==2:
            normalized=p.process['action'].transform(legal)
            blocked=torch.from_numpy(normalized).float().cuda().reshape(1,1,4,40)
            s1=p.solver.level_solvers[1];s2=p.solver.level_solvers[2]
            native=[]
            for offset in (0,5,10,15,20):
                raw=saved['environment']['infos'] if offset==0 else executions[0]['infos'][offset-1]
                native.append(encode(p,raw)[1])
            stream=torch.cat(native,dim=1).cuda().unsqueeze(1)
            macro=s1.model._encode_actions_up(stream,blocked,pad=0,dense=False)[:,0].cpu()
            assert macro.shape[1]==2
            info=fresh_info(p,saved['environment']['infos'],2,target,2)
            out=s2._rollout_final_actions(info,macro)
            interface_pred=projected(p,2,dict(input=info,output=dict(predictions=out)))[:,-1:]
            bounds=s2._get_action_clip_bounds()
            if bounds is not None:
                inside=bool(((macro>=bounds[0].cpu()) & (macro<=bounds[1].cpu())).all())
    metrics=dict(physical_replay_exact=True,legal_actions=True,
        witness_model_mse=mse(pred,target),witness_interface_model_mse=mse(interface_pred,target),
        witness_macro_in_solver_bounds=inside,
        replay_target_mse=[mse(z,target) for z in embeddings[1:]],
        start_mse=mse(start,target),
        displacement_xy=float(np.linalg.norm(executions[0]['states'][-1,:2]-source['states'][0,:2])),
        crosses_termination=bool(executions[0]['done'].any()),
        clipping_preserves_qpos_qvel=bool(np.array_equal(executions[0]['states'],source['states'][1:])))
    return dict(metrics=metrics,target=target,prediction=pred,interface_prediction=interface_pred,
        macro_actions=macro,actions=legal,execution=executions,embeddings=embeddings)
