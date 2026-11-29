"""E043 single-task native evaluation; observer logging does not select controls."""
import argparse,copy,os,random,signal,time,traceback
from io_utils import ROOT,W,read,write,save,load,cpu,digest,sha,now,verify,settings,seeds_all,runtime_imports

def physical(world):
    """Diagnostic state with RNG. Not fed to the policy or used to resume."""
    import numpy as np
    e=world.envs.unwrapped.envs[0].unwrapped
    out={'np_random':copy.deepcopy(e.np_random.bit_generator.state)}
    if hasattr(e,'agent_position'):
        for k in ('agent_position','target_position','distractor_positions','_n_active','closed_door','_distractor_goals','_distractor_phase','_distractor_steps_since_phase_switch','_distractor_steps_since_teleport'):
            if hasattr(e,k):out[k]=cpu(getattr(e,k))
        c=getattr(e,'_distractor_controller',None)
        if c is not None:out['controller']={k:cpu(v) if k!='rng' else copy.deepcopy(v.bit_generator.state) for k,v in vars(c).items() if k!='cfg'}
    else:
        out['bodies']=[dict(position=list(b.position),velocity=list(b.velocity),angle=b.angle,angular_velocity=b.angular_velocity,force=list(b.force),torque=b.torque) for b in (e.agent,e.block)]
        out['goal_state']=cpu(e.goal_state)
        out['rng']=copy.deepcopy(e.rng.bit_generator.state)
    if 'bodies' in out:
        for body in out['bodies']:
            assert all(np.isfinite(np.asarray(v)).all() for v in body.values()),'nonfinite physical body'
    else:
        for name in ('agent_position','target_position'):
            assert np.isfinite(np.asarray(out[name])).all(),('nonfinite active state',name)
        d=np.asarray(out['distractor_positions']);n=int(out['_n_active'])
        assert np.isfinite(d[:n]).all() and np.isnan(d[n:]).all(),'invalid distractor active mask'
    return out

def run(job):
    import numpy as np,torch
    from omegaconf import OmegaConf
    from torch.nn.attention import sdpa_kernel,SDPBackend
    verify();settings();seeds_all(job['seed'])
    pe,swm=runtime_imports()
    out=ROOT/'attempts'/job['key'];assert not out.exists(),('no overwrite',job['key']);out.mkdir(parents=True)
    started=time.time();step=0;actions=[];flags=[];states=[];inputs=[];solves=[];counts={};active={};grad_handles=[]
    def progress(status):write(ROOT/'progress'/f"{job['key']}.json",dict(updated=now(),epoch=time.time(),pid=os.getpid(),step=step,status=status,job=job,elapsed=time.time()-started))
    def stop(*_):raise InterruptedError('signal/STOP')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    cfg=OmegaConf.load(ROOT/'configs'/f"{job['group']}.yaml");cfg.seed=job['seed'];cfg.policy=str(ROOT/'assets/ckpts'/job['env']/f"{job['env']}_hjepa_l{job['levels']}"/f"seed{job['seed']}"/f"{job['env']}_hjepa_l{job['levels']}_object.ckpt")
    cfg.cache_dir=str(W/'legacy/home_data');cfg.world.num_envs=1;cfg.world.max_episode_steps=2*int(cfg.eval.eval_budget)
    process=pe._build_eval_process_from_policy_normalizer(cfg)
    model=pe.load_model(cfg);assert model.num_levels==job['levels']
    transform={k:pe.img_transform(cfg) for k in ('pixels','goal')}
    policy=pe._build_policy(cfg,process,transform,model=model)
    for s in policy.solver.level_solvers.values():s.torch_gen.manual_seed(job['seed']+job['task'])
    world=swm.World(**OmegaConf.to_container(cfg.world,resolve=True),image_shape=(224,224));world.set_policy(policy)
    payload=load(ROOT/'assets'/f"{job['env']}_tasks_seeded.pt");t=job['task']
    chunk={**payload,'data':[copy.deepcopy(payload['data'][t])],'episodes_idx':[payload['episodes_idx'][t]]}
    save(out/'identity.pt',dict(job=job,config=OmegaConf.to_container(cfg,resolve=True),source_episode=payload['episodes_idx'][t],task=chunk['data'][0],source_sha=read(ROOT/'TASK_PROVENANCE.json')[job['env']],process=process,checkpoint_sha=sha(cfg.policy),model_type=str(type(model)),normalizer_embedded=cpu(getattr(model,'normalizer_artifact',None))))
    original_reset=world.reset
    def reset(*a,**kw):
        expected=read(ROOT/'TASK_PROVENANCE.json')[job['env']]['environment_seeds'][job['task']]
        actual=kw.get('seed',a[0] if a else None)
        assert actual is not None and np.asarray(actual).reshape(-1).tolist()==[expected],('environment seed not applied',actual,expected)
        # Gymnasium 1.2 vector reset requires Python int elements, not np.int64.
        if a:a=(np.asarray(actual).reshape(-1).tolist(),*a[1:])
        else:kw['seed']=np.asarray(actual).reshape(-1).tolist()
        result=original_reset(*a,**kw);save(out/'reset.pt',dict(args=a,kwargs=kw,physical=physical(world)));return result
    world.reset=reset
    if job.get('log',True):
        for level,s in policy.solver.level_solvers.items():
            old_init=s.init_action;old_cost=s.model.get_cost;old_solve=s.solve
            def init(*a,_s=s,_fn=old_init,**kw):
                result=_fn(*a,**kw);active[_s.level]['initial']=cpu(_s.init);return result
            def cost(info,x,_s=s,_fn=old_cost):
                val=_fn(info,x);assert bool(torch.isfinite(val).all()),'nonfinite cost'
                v=active[_s.level]
                if torch.is_grad_enabled():
                    i=len(v['costs']);v['costs'].append(cpu(val))
                    if i in (0,1,5,10,20,40):v['snapshots'][i]=cpu(x)
                    def grad(g,_v=v,_x=x):
                        _v['grad_norms'].append(float(g.norm()));return g
                    if i==0:x.register_hook(grad)
                else:v.update(final=cpu(x),final_costs=cpu(val))
                return val
            def solve(*a,_s=s,_fn=old_solve,**kw):
                counts[_s.level]=counts.get(_s.level,0)+1
                key=f'{step:04d}_l{_s.level}_{counts[_s.level]:04d}'
                rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(),solver=_s.torch_gen.get_state())
                active[_s.level]=dict(key=key,physical_step=step,level=_s.level,costs=[],snapshots={},grad_norms=[],input=cpu(a[0] if a else kw.get('info_dict',{})),rng=cpu(rng),planning_kwargs=cpu(kw),parent_boundary=step)
                start=time.time();result=_fn(*a,**kw);v=active[_s.level]
                assert bool(torch.isfinite(result['actions']).all())
                v.update(output=cpu(result),record=cpu(_s.solve_records[-1]),elapsed=time.time()-start,post_rng=cpu(_s.torch_gen.get_state()),snapshot_timing='pre_update; final is post_update')
                v['snapshots']['last']=v['final'];v['winner']=cpu(torch.argsort(v['final_costs'],dim=1)[:,0])
                v['update_norms_between_saved_snapshots']=[float((v['snapshots'][b]-v['snapshots'][a]).float().norm()) for a,b in zip(list(v['snapshots'])[:-1],list(v['snapshots'])[1:])]
                save(out/'solves'/f'{key}.pt',v);solves.append(dict(key=key,level=_s.level,physical_step=step,n_iters=v['record']['n_iters'],hash=digest({k:v[k] for k in ('initial','final','final_costs','output','post_rng')})))
                progress('solving');return result
            s.init_action=init;s.model.get_cost=cost;s.solve=solve
    original_action=policy.get_action
    def get_action(info,**kw):
        guard=read(ROOT/'CONFIG.json')
        if (ROOT/'STOP').exists() or time.time()>guard['deadline_epoch']:raise InterruptedError('STOP/deadline')
        if job['phase']=='engineering' and time.time()>guard['engineering_deadline_epoch']:raise InterruptedError('engineering deadline')
        inputs.append(digest(info))
        if step==0:
            states.append(physical(world));save(out/'initial.pt',dict(input=cpu(info),physical=states[0],python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(),solver_rng={l:s.torch_gen.get_state() for l,s in policy.solver.level_solvers.items()}))
        if not policy._action_buffer and job.get('log',True):save(out/'boundaries'/f'{step:04d}.pt',dict(input=cpu(info),physical=physical(world),steps_taken=policy._steps_taken,solver_rng={l:s.torch_gen.get_state() for l,s in policy.solver.level_solvers.items()}))
        a=original_action(info,**kw);assert np.isfinite(a).all();actions.append(np.asarray(a).copy());return a
    policy.get_action=get_action
    original_step=world.step
    def physical_step():
        nonlocal step
        original_step();step+=1;states.append(physical(world));flags.append([bool(world.terminateds[0]),bool(world.truncateds[0])]);progress('stepping')
        if job.get('stop_at') and step>=job['stop_at']:os.kill(os.getpid(),signal.SIGTERM)
    world.step=physical_step
    complete=False;metrics=None;error=None
    try:
        progress('loaded')
        with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
            metrics=world.evaluate_from_dataset(None,episodes_idx=None,start_steps=None,load_eval_trajs_path=chunk,goal_offset_steps=cfg.eval.goal_offset_steps,eval_budget=int(cfg.eval.eval_budget),callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),process=process,start_state_mode='dataset_full',goal_state_mode='dataset_full')
        assert step==int(cfg.eval.eval_budget);complete=True
    except BaseException as e:error=repr(e);traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        save(out/'trajectory.pt',dict(states=states,actions=actions,flags=flags,input_hashes=inputs,solves=solves))
        write(out/'solve_records.json',pe.pop_solve_records(policy.solver))
        result=dict(job=job,complete=complete,metrics=metrics,error=error,steps=step,success=bool(any(x[0] for x in flags)),elapsed=time.time()-started,ended=now(),trace_sha=sha(out/'trajectory.pt'),peak_memory_bytes=torch.cuda.max_memory_allocated())
        write(out/'RESULT.json',result);write(ROOT/'receipts'/f"{job['key']}.json",result);progress('complete' if complete else 'interrupted');world.close()
    return 0 if complete else 2
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key');args=p.parse_args()
    raise SystemExit(run(read(ROOT/'JOBS.json')[args.key]))
