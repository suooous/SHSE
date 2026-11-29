"""Execute unmodified tracked eval.py; hooks only retain evidence and budget guards."""
import argparse,copy,os,runpy,signal,sys,time,traceback,random
from pathlib import Path
from io_utils import ROOT,W,read,write,save,load,cpu,digest,sha,now,verify,runtime_imports
from physical import physical

def main(job):
    import numpy as np,torch
    verify();pe,swm=runtime_imports()
    from omegaconf import OmegaConf
    output=ROOT/'attempts'/job['key'];assert not output.exists(),'no automatic resume/overwrite';output.mkdir(parents=True)
    started=time.time();current={};counter=0;policy=None;model_signature=None
    def guard():
        cfg=read(ROOT/'CONFIG.json')
        if (ROOT/'STOP').exists() or time.time()>cfg['deadline_epoch']:raise InterruptedError('STOP/deadline')
        if job['phase']=='engineering' and time.time()>cfg['engineering_deadline_epoch']:raise InterruptedError('engineering deadline')
    def progress(status):
        write(ROOT/'progress'/f"{job['key']}.json",dict(updated=now(),epoch=time.time(),pid=os.getpid(),job=job,task=current.get('task'),step=current.get('step',0),completed_tasks=counter,status=status,elapsed=time.time()-started))
    def stop(*_):raise InterruptedError('signal/STOP')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def rng_snapshot():
        return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(),solver={l:s.torch_gen.get_state() for l,s in policy.solver.level_solvers.items()})
    old_build=pe._build_policy
    def build(*a,**kw):
        nonlocal policy,model_signature
        policy=old_build(*a,**kw)
        model_signature=digest(policy.solver.level_models[0].normalizer_artifact) if hasattr(policy.solver.level_models[0],'normalizer_artifact') else None
        for level,s in policy.solver.level_solvers.items():
            old_init=s.init_action;old_cost=s.model.get_cost;old_solve=s.solve
            def init(*a,_s=s,_fn=old_init,**kw):
                v=_fn(*a,**kw);current['active'][_s.level]['initial']=cpu(_s.init);return v
            def cost(info,x,_s=s,_fn=old_cost):
                val=_fn(info,x);assert bool(torch.isfinite(val).all())
                v=current['active'][_s.level]
                if torch.is_grad_enabled():
                    i=len(v['costs']);v['costs'].append(cpu(val))
                    if i in (0,1,5,10,20,40):v['snapshots'][i]=cpu(x)
                    if i==0:
                        def hook(g,_v=v):_v['grad_norms'].append(float(g.norm()));return g
                        x.register_hook(hook)
                else:v.update(final=cpu(x),final_costs=cpu(val))
                return val
            def solve(*a,_s=s,_fn=old_solve,**kw):
                guard();current['calls']+=1;key=f"{current['step']:04d}_l{_s.level}_{current['calls']:04d}"
                current['active'][_s.level]=dict(physical_step=current['step'],level=_s.level,input=cpu(a[0] if a else kw.get('info_dict',{})),rng=cpu(rng_snapshot()),costs=[],snapshots={},grad_norms=[],kwargs=cpu(kw))
                result=_fn(*a,**kw);v=current['active'][_s.level];assert bool(torch.isfinite(result['actions']).all())
                v.update(output=cpu(result),record=cpu(_s.solve_records[-1]),post_rng=cpu(_s.torch_gen.get_state()),snapshot_timing='pre_update; last post_update');v['snapshots']['last']=v['final'];v['winner']=cpu(torch.argsort(v['final_costs'],dim=1)[:,0])
                save(current['out']/'solves'/f'{key}.pt',v);current['solve_keys'].append(key);progress('solving');return result
            s.init_action=init;s.model.get_cost=cost;s.solve=solve
        old_action=policy.get_action
        def action(info,**kw):
            guard();current['inputs'].append(digest(info))
            if current['step']==0:
                current['states'].append(physical(current['world']));save(current['out']/'initial.pt',dict(input=cpu(info),physical=current['states'][0],rng=cpu(rng_snapshot())))
            if not policy._action_buffer:save(current['out']/'boundaries'/f"{current['step']:04d}.pt",dict(input=cpu(info),physical=physical(current['world']),rng=cpu(rng_snapshot()),steps_taken=policy._steps_taken))
            result=old_action(info,**kw);assert np.isfinite(result).all();current['actions'].append(np.asarray(result).copy());return result
        policy.get_action=action;return policy
    pe._build_policy=build
    old_reset=swm.World.reset
    def reset(world,*a,**kw):
        supplied=kw.get('seed',a[0] if a else None);assert supplied is None,'unexpected injected env seed'
        result=old_reset(world,*a,**kw);save(current['out']/'reset.pt',dict(supplied_seed=None,physical=physical(world),np_random_seed=int(world.envs.unwrapped.envs[0].unwrapped.np_random_seed),args=cpu(a),kwargs=cpu(kw)));return result
    swm.World.reset=reset
    old_step=swm.World.step
    def step(world):
        guard();old_step(world);current['step']+=1;current['states'].append(physical(world));current['flags'].append([bool(world.terminateds[0]),bool(world.truncateds[0])]);progress('stepping')
        if job.get('stop_at') and current['step']>=job['stop_at']:os.kill(os.getpid(),signal.SIGTERM)
    swm.World.step=step
    old_eval=swm.World.evaluate_from_dataset
    def evaluate(world,*a,**kw):
        nonlocal counter
        guard();task=counter;out=output/'tasks'/f'{task:02d}';out.mkdir(parents=True)
        current.clear();current.update(world=world,task=task,out=out,step=0,states=[],actions=[],flags=[],inputs=[],calls=0,active={},solve_keys=[])
        data=kw.get('load_eval_trajs_path');assert isinstance(data,dict) and len(data['data'])==1 and 'seed' not in data['data'][0]
        save(out/'identity.pt',dict(job=job,task=task,source_episode=data['episodes_idx'][0],source_task=data['data'][0],rng=cpu(rng_snapshot()),kwargs={k:cpu(v) for k,v in kw.items() if k not in ('load_eval_trajs_path','process')}))
        progress('loaded');ok=False;error=None;metrics=None;t=time.time()
        try:
            metrics=old_eval(world,*a,**kw);assert current['step']==(210 if job['env']=='fourroom' else 90);ok=True;return metrics
        except BaseException as e:error=repr(e);raise
        finally:
            # Preserve evidence against repeated external termination signals during writes.
            previous_term=signal.signal(signal.SIGTERM,signal.SIG_IGN)
            previous_int=signal.signal(signal.SIGINT,signal.SIG_IGN)
            save(out/'trajectory.pt',dict(states=current['states'],actions=current['actions'],flags=current['flags'],input_hashes=current['inputs'],solve_keys=current['solve_keys']))
            receipt=dict(job=dict(job,task=task),complete=ok,error=error,steps=current['step'],success=any(x[0] for x in current['flags']),metrics=metrics,elapsed=time.time()-t,ended=now(),trace_sha=sha(out/'trajectory.pt'),peak_memory_bytes=torch.cuda.max_memory_allocated())
            write(out/'RESULT.json',receipt);write(ROOT/'receipts'/f"{job['key']}_t{task:02d}.json",receipt)
            counter+=int(ok);progress('task_complete' if ok else 'interrupted')
            signal.signal(signal.SIGTERM,previous_term);signal.signal(signal.SIGINT,previous_int)
    swm.World.evaluate_from_dataset=evaluate
    write(output/'RUNTIME_SETTINGS.json',dict(updated=now(),job=job,torch_version=torch.__version__,deterministic=torch.are_deterministic_algorithms_enabled(),float32_matmul_precision=torch.get_float32_matmul_precision(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,extra_environment={k:os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG','PYTHONHASHSEED','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')}))
    config=read(ROOT/'CONFIG.json');model=config['models'][job['group']][str(job['seed'])]
    native=ROOT/'code/repo/h_jepa/eval.py';sys.argv=[str(native),'--config-name',job['group'],f"seed={job['seed']}",f'policy={model}',f'output.dir={output}/native']
    if job['phase']=='engineering':sys.argv+=['eval.num_eval=1']
    write(output/'COMMAND.json',dict(argv=sys.argv,cwd=str(native.parent),source_sha=sha(native)))
    rc=0;error=None
    try:os.chdir(native.parent);runpy.run_path(str(native),run_name='__main__')
    except BaseException as e:rc=2;error=repr(e);traceback.print_exc()
    finally:
        write(ROOT/'job_receipts'/f"{job['key']}.json",dict(updated=now(),job=job,complete=rc==0,completed_tasks=counter,error=error,elapsed=time.time()-started,peak_memory_bytes=torch.cuda.max_memory_allocated()));progress('complete' if rc==0 else 'interrupted')
    return rc
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key');a=p.parse_args();raise SystemExit(main(read(ROOT/'JOBS.json')[a.key]))
