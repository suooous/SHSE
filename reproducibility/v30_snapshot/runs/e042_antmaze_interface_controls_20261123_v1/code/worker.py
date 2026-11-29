"""Fresh-process official native evaluation from a read-only task snapshot."""
import copy,os,random,signal,sys,time,traceback
from pathlib import Path
from io_utils import *

def main():
    verify();key=sys.argv[1];jobs=read(ROOT/'JOBS.json')
    job=jobs[key]
    if job.get('kind')=='bank':
        from bank import generate
        result=generate(job['root'],job['task'],ROOT/'banks'/f"r{job['root']}_t{job['task']}.pt")
        write(ROOT/'done'/f'{key}.json',dict(job=job,complete=True,**result));return
    settings();import torch,numpy as np
    for path,h in read(ROOT/'ASSET_MANIFEST.json').items():assert sha(path)==h
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from omegaconf import OmegaConf
    import physics
    from bank import config,close,stable_renderer
    pe,swm=runtime_imports();seed=job['seed'];task=job['task'];planner=seed+task+job.get('planner_offset',0)
    seeds_all(planner);cfg=config(seed)
    model=pe.load_model(cfg);process=pe._build_eval_process_from_policy_normalizer(cfg,model=model)
    policy=pe._build_policy(cfg,process,{'pixels':pe.img_transform(cfg),'goal':pe.img_transform(cfg)},model=model)
    world=swm.World(**OmegaConf.to_container(cfg.world,resolve=True),image_shape=(64,64),verbose=0);stable_renderer(world);world.set_policy(policy)
    for s in policy.solver.level_solvers.values():s.torch_gen.manual_seed(planner)
    assert [policy.solver.level_solvers[l].num_samples for l in (1,2,3)]==[100,100,400]
    assert all(s.n_steps==90 for s in policy.solver.level_solvers.values())
    assert policy.eval_budget==350
    model_properties=[dict(level=i+1,training=m.training,temporal_stride=getattr(m,'temporal_stride',None),temporal_window_size=getattr(m,'temporal_window_size',None)) for i,m in enumerate(policy.solver.level_models)]
    assert all(not m.training for m in policy.solver.level_models)
    assert all(p['temporal_window_size']==1 for p in model_properties)
    assert all(model_properties[i]['temporal_stride']==2 for i in (1,2))
    assert policy.solver._level_plan_config(1).action_block==5
    assert policy.solver._level_plan_config(2).action_cost_weight==0.0
    attempt=ROOT/'attempts'/key/str(time.time_ns());attempt.mkdir(parents=True)
    bankpath=ROOT/'banks'/f"r{job['root']}_t{task}.pt";bank=load(bankpath)
    assert sha(bankpath)==read(ROOT/'BANK_MANIFEST.json')[str(bankpath)]
    assert bank['content_hash']==digest({k:v for k,v in bank.items() if k!='content_hash'})
    states=[];actions=[];flags=[];inputs=[];solve_hashes=[];witness_hashes=[];step=0;calls=0;started=time.time();active={};last_progress=0;planning_intervals=[]
    def progress(phase):
        write(ROOT/'progress'/f'{key}.json',dict(updated=now(),pid=os.getpid(),phase=phase,step=step,solves=calls,attempt=attempt,job=job))
    def interrupted(signum,frame):raise InterruptedError(f'signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    expected=read(ROOT/'BASELINES.json')[f'{seed}:{task}']
    assert sha(expected['receipt'])==expected['receipt_sha']
    assert sha(Path(expected['attempt'])/'witnesses/0040.pt')==expected['witness_sha']
    baseline=load(Path(expected['attempt'])/'trajectory.pt')
    reference=None
    if job.get('reference_arm'):
        ref=read(ROOT/'REFERENCES.json')[f"{job['reference_arm']}:{seed}:{task}"]
        assert sha(ref['receipt'])==ref['sha']
        reference=load(Path(read(ref['receipt'])['attempt'])/'trajectory.pt')
    from commitment import Commitment
    graph=Commitment(policy,job['arm'],job)
    fixed_reference=None
    if job['arm'] in ('R1','P1') and not job.get('force_gate'):
        ref=read(ROOT/'REFERENCES.json')[f'FIXED:{seed}:{task}']
        assert sha(ref['receipt'])==ref['sha']
        fixed_reference=load(Path(read(ref['receipt'])['attempt'])/'trajectory.pt')
    for lvl,solver in policy.solver.level_solvers.items():
        original_init=solver.init_action;original_cost=solver.model.get_cost;original_solve=solver.solve
        def init(*a,_s=solver,_fn=original_init,**kw):
            active[_s.level]=dict(level=_s.level,physical_step=step,branch=graph.branch,iterations=[],snapshots={},pre_rng=cpu(_s.torch_gen.get_state()))
            _s._e035_active=active[_s.level]
            out=_fn(*a,**kw);active[_s.level]['initial']=cpu(_s.init);return out
        def cost(info,x,_s=solver,_fn=original_cost):
            out=_fn(info,x);assert bool(torch.isfinite(out).all())
            v=active[_s.level]
            if torch.is_grad_enabled():
                i=len(v['iterations']);v['iterations'].append(cpu(out))
                if i in [0,1,5,10,20,40]:v['snapshots'][i]=cpu(x)
                if job['phase']=='engineering' and job['arm']=='A2' and graph.branch=='side' and _s.level==2 and i==0:
                    g=torch.autograd.grad(out.sum(),x,retain_graph=True)[0]
                    assert bool(torch.isfinite(g).all()) and out.requires_grad
                    assert not info.get('goal_embed_0_in_upper_space') and info['cost_last_n']==1
                    v['local_goal_graph']=dict(connected=True,gradient_norm=float(g.norm()),cost_spread=float(out.max()-out.min()),goal_hash=digest(info['goal_embed_0']))
            else:v.update(final=cpu(x),final_costs=cpu(out))
            return out
        def solve(*a,_s=solver,_fn=original_solve,**kw):
            nonlocal calls
            solve_started=time.time();out=_fn(*a,**kw);planning_intervals.append([solve_started,time.time()]);v=active[_s.level];calls+=1
            v.update(output=cpu(out),post_rng=cpu(_s.torch_gen.get_state()),call_id=calls,record=cpu(_s.solve_records[-1]));v['snapshots']['last']=v['final']
            h=digest({k:x for k,x in v.items() if k!='record'});solve_hashes.append(h)
            v['input']=cpu(a[0] if a else kw.get('info_dict',{}));save(attempt/'solves'/f'{calls:04d}.pt',v)
            progress('solving');return out
        solver.init_action=init;solver.model.get_cost=cost;solver.solve=solve
    original_action=policy.get_action
    def get_action(info,**kwargs):
        inputs.append(digest(info))
        graph.observe(step,any(x[0] for x in flags))
        if (job['arm']=='B' or not any(e.get('selected')=='hold' for e in graph.events)):
            assert inputs[-1]==baseline['input_hashes'][step],('native input prefix',step)
            assert np.array_equal(states[-1],baseline['states'][step]),('native state prefix',step)
        if fixed_reference is not None and not any(e.get('chosen_release') for e in graph.events):
            assert inputs[-1]==fixed_reference['input_hashes'][step],('Fixed input before release',step)
            assert np.array_equal(states[-1],fixed_reference['states'][step]),('Fixed state before release',step)
        if (ROOT/'STOP').exists():raise InterruptedError('STOP')
        cfg_guard=read(ROOT/'CONFIG.json')
        if time.time()>cfg_guard['deadline_epoch']:raise InterruptedError('deadline')
        if len(policy._action_buffer)==0:
            witness=dict(environment=physics.env_capture(world),input=cpu(info),python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(),solver_rng={l:s.torch_gen.get_state() for l,s in policy.solver.level_solvers.items()},steps_taken=policy._steps_taken,action_buffer=cpu(list(policy._action_buffer)))
            witness_hashes.append(digest(witness));save(attempt/'witnesses'/f'{step:04d}.pt',witness)
        a=original_action(info,**kwargs);actions.append(np.asarray(a).copy());return a
    policy.get_action=get_action
    # Restore the captured initialized task at the normal evaluator's first step.
    def neutral(init,goal,*modes):
        init.clear();init.update(copy.deepcopy(bank['neutral']['init']));goal.clear();goal.update(copy.deepcopy(bank['neutral']['goal']))
    world._apply_xy_neutral_eval_state=neutral
    original_step=world.step
    def physical_step():
        nonlocal step
        if step==0:
            policy.reset();physics.env_restore(world,bank['environment']);world.states=copy.deepcopy(bank['world_state'])
            world.envs.unwrapped._autoreset_envs=np.zeros(1,dtype=bool);world.terminateds=np.zeros(1,dtype=bool);world.truncateds=np.zeros(1,dtype=bool)
            assert digest(physics.env_capture(world))==digest(bank['environment']),'environment restore mismatch'
            seeds_all(planner)
            for s in policy.solver.level_solvers.values():s.torch_gen.manual_seed(planner)
            save(attempt/'initial.pt',dict(environment=physics.env_capture(world),python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(),solver_rng={l:s.torch_gen.get_state() for l,s in policy.solver.level_solvers.items()}))
            states.append(physics.raw_state(world)[0])
        original_step();step+=1;states.append(physics.raw_state(world)[0]);flags.append([bool(world.terminateds[0]),bool(world.truncateds[0])]);progress('stepping')
        if job.get('stop_gate') and step==job.get('stop_at',60):os.kill(os.getpid(),signal.SIGTERM)
        if job.get('limit') and step>=job['limit']:raise InterruptedError('prespecified short engineering endpoint')
    world.step=physical_step
    payload=load(ROOT/'assets/tasks.pt');chunk={**payload,'data':[payload['data'][task]],'episodes_idx':[task]}
    progress('loaded');complete=False;error=None;metrics=None
    try:
        if job.get('load_gate'):
            write(ROOT/'load_ready'/f'{key}.json',dict(updated=now(),pid=os.getpid()))
            load_keys=[k for k,j in jobs.items() if j.get('load_gate')]
            wait_start=time.time()
            while not all((ROOT/'load_ready'/f'{k}.json').exists() for k in load_keys):
                assert time.time()-wait_start<600,'load barrier timeout'
                if (ROOT/'STOP').exists():raise InterruptedError('STOP before load barrier')
                time.sleep(.2)
        with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
            metrics=world.evaluate_from_dataset(None,episodes_idx=None,start_steps=None,load_eval_trajs_path=chunk,goal_offset_steps=cfg.eval.goal_offset_steps,eval_budget=350,
                callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),process=process,start_state_mode='xy_neutral',goal_state_mode='xy_neutral')
        complete=True
    except InterruptedError as e:
        if job.get('limit') and not job.get('stop_gate') and step==job['limit']:complete=True
        else:error=repr(e)
    except BaseException as e:error=repr(e);traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        trace=dict(states=np.asarray(states),actions=np.asarray(actions),flags=np.asarray(flags),input_hashes=inputs,solve_hashes=solve_hashes,witness_hashes=witness_hashes)
        save(attempt/'trajectory.pt',trace)
        save(attempt/'COMMITMENT.pt',graph.events)
        save(attempt/'COMPUTE.pt',graph.calls)
        baseline_exact=None
        if complete and job['arm']=='B':
            baseline_exact=all(np.array_equal(trace[k],baseline[k][:len(trace[k])]) for k in ('states','actions','flags'))
            if not baseline_exact:complete=False;error='historical baseline mismatch'
        reference_exact=None
        if complete and reference is not None:
            reference_exact=all(np.array_equal(trace[k],reference[k][:len(trace[k])]) for k in ('states','actions','flags')) and trace['input_hashes']==reference['input_hashes'][:len(trace['input_hashes'])]
            if not reference_exact:complete=False;error='historical reference mismatch'
        row=dict(planning_intervals=planning_intervals,semantic_checks=graph.semantic_checks,reference_exact=reference_exact,code_manifest_sha256=sha(ROOT/'CODE_MANIFEST.json'),native_seconds=graph.native_seconds,side_seconds=graph.side_seconds,side_calls=graph.side_calls,events_count=len(graph.events),baseline_exact=baseline_exact,initialization_steps=5,intervened=any(e['selected']=='hold' for e in graph.events),job=job,attempt=attempt,complete=complete,error=error,steps=step,success=int(any(x[0] for x in flags)),planner_seed=planner,
            initial_hash=digest(load(attempt/'initial.pt')) if (attempt/'initial.pt').exists() else None,
            trajectory_hash=digest(trace),component_hashes={k:digest(v) for k,v in trace.items()},bank_sha256=sha(bankpath),bank_content_hash=bank['content_hash'],
            world_model_sha256=sha(cfg.policy),normalizer_sha256=sha(Path(cfg.policy).with_name('normalizer.pt')),seconds=time.time()-started,metrics=metrics,
            model_properties=model_properties,action_block=5,replanning_interval=10,peak_torch_gib=torch.cuda.max_memory_allocated()/2**30,actual_imports=dict(planning_eval=pe.__file__,world=swm.__file__,solver=sys.modules[type(next(iter(policy.solver.level_solvers.values()))).__module__].__file__),
            settings=dict(deterministic=torch.are_deterministic_algorithms_enabled(),tf32=False,sdpa='MATH',cpu_threads=1),updated=now())
        write(attempt/'result.json',row);close(world)
        if complete:write(ROOT/'done'/f'{key}.json',row)
        else:write(ROOT/'errors'/f'{key}.json',row)
    if not complete and not job.get('stop_gate'):raise RuntimeError(error)
if __name__=='__main__':main()
