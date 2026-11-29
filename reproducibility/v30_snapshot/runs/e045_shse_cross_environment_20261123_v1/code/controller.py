"""Finite E045 engineering/formal controller; frozen jobs, no retries or new stage."""
import argparse,fcntl,os,signal,subprocess,time,traceback,shutil,json
from io_utils import *

def env_for(gpu):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env

def queue(phase):
    cfg=read(ROOT/'CONFIG.json');jobs=read(ROOT/'JOBS.json');pending=[k for k,j in jobs.items() if j['phase']==phase]
    # All16 load barrier jobs must launch before other jobs occupy slots.
    pending.sort(key=lambda k:0 if jobs[k].get('load_gate') else 1)
    assert not any((ROOT/'attempts'/k).exists() for k in pending),'no overwrite/resume'
    active={};finished=[];failed=[];last=0;handles=[];resource_peak=[0,0]
    def halt(*_):raise InterruptedError('controller signal')
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    try:
        while pending or active:
            if (ROOT/'STOP').exists() or time.time()>cfg['deadline_epoch']:raise InterruptedError('STOP/deadline')
            if phase=='engineering' and time.time()>cfg['engineering_deadline_epoch']:raise InterruptedError('engineering deadline')
            if shutil.disk_usage(ROOT).free<cfg['free_reserve_bytes'] or storage()>cfg['storage_max_bytes']:raise InterruptedError('disk cap/free reserve')
            for gpu in (0,1):
                cap=8-sum(jobs[k]['gpu']==gpu for k in active)
                for k in [k for k in pending if jobs[k]['gpu']==gpu][:cap]:
                    pending.remove(k);(ROOT/'logs').mkdir(exist_ok=True);f=(ROOT/'logs'/f'{k}.log').open('w');handles.append(f)
                    p=subprocess.Popen([str(PYTHON),str(ROOT/'code/worker.py'),k],env=env_for(gpu),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    active[k]=(p,time.time());write(ROOT/'launched'/f'{k}.json',dict(updated=now(),pid=p.pid,job=jobs[k]))
            for k,(p,started) in list(active.items()):
                rc=p.poll()
                if rc is not None:
                    del active[k];path=ROOT/'receipts'/f'{k}.json';r=read(path) if path.exists() else None
                    stop=jobs[k].get('stop_at')
                    valid=bool(r and ((rc==0 and r['complete']) or (stop and rc==2 and r['steps']==10 and not r['complete'])))
                    (finished if valid else failed).append(k)
                else:
                    path=ROOT/'progress'/f'{k}.json';epoch=read(path)['epoch'] if path.exists() else started
                    if time.time()-started>4*3600 or time.time()-epoch>1800:raise InterruptedError('worker timeout '+k)
            if failed:raise RuntimeError('job failed '+repr(failed))
            if time.time()-last>15 or not active:
                query=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
                gpuvalues=[[int(v.strip()) for v in line.split(',')] for line in query.stdout.strip().splitlines()] if query.returncode==0 else []
                for g,v in enumerate(gpuvalues):resource_peak[g]=max(resource_peak[g],v[0])
                if any(v[0]>28*1024 for v in gpuvalues):raise InterruptedError('GPU memory engineering reserve exceeded')
                s=dict(updated=now(),phase=phase,active={k:dict(pid=p.pid,gpu=jobs[k]['gpu']) for k,(p,t) in active.items()},done=len(finished),total=600 if phase=='formal' else 37,pending=len(pending),failed=failed,gpu_memory_mib_utilization=gpuvalues,peak_gpu_memory_mib=resource_peak)
                write(ROOT/'STATUS.json',s)
                with (ROOT/'STATUS_HISTORY.jsonl').open('a') as f:f.write(json.dumps(s)+'\n')
                last=time.time()
            time.sleep(1)
    finally:
        for p,t in active.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p,t in active.values():
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for f in handles:f.close()

def validate():
    import numpy as np
    checks=[];steps=0;newbytes=0;durations=[];triggered={};load_keys=[]
    jobs=read(ROOT/'JOBS.json')
    for k,j in jobs.items():
        if j['phase']!='engineering':continue
        r=read(ROOT/'receipts'/f'{k}.json');steps+=r['steps']
        if j.get('stop_at'):assert not r['complete'] and r['steps']==10;continue
        assert r['complete'] and r['side_restored']
        if j['arm']=='B':assert r['baseline_exact'],('baseline trajectory mismatch',k)
        events=load(ROOT/'attempts'/k/'SHSE_EVENTS.pt')
        side=[e for e in events if e['side_computed']]
        assert all(e['side_restored'] and e['physical_step']%20==10 and e['deadline']==e['physical_step']+10 and e['side_horizon']==1 for e in side)
        assert all(e['side_target']==('new' if j['arm']=='N1' else 'old') for e in side)
        if j['arm'] in ('FIXED','N1'):
            triggered[(j['group'],j['seed'],j['arm'])]=triggered.get((j['group'],j['seed'],j['arm']),0)+len(side)
        out=ROOT/'attempts'/k
        short_by_step={}
        for f in (out/'solves').glob('*.pt'):
            candidate=load(f)
            if candidate['branch']=='side' and candidate['level']==2:short_by_step[candidate['physical_step']]=candidate
        for f in (out/'solves').glob('*.pt'):
            s=load(f);assert len(s['costs'])==len(s['grad_norms'])>0 and np.isfinite(s['grad_norms']).all()
            if s['branch']=='side' and s['level']==2:
                assert s['planning_kwargs']['planning_horizon']==1
                short_by_step[s['physical_step']]=s
                ev=next(e for e in side if e['physical_step']==s['physical_step'])
                assert digest(s['input']['goal_embed_0'])==ev['side_goal_hash']
            if s['branch']=='side' and s['level']==1:
                short=short_by_step[s['physical_step']]
                assert digest(s['input']['goal_action'])==digest(short['output']['actions'][:,:1])
                assert digest(s['input']['goal_embed_0'])==digest(short['output']['predictions']['predicted_embed_0'][:,1:2])
                assert float(s['input']['action_cost_weight'])==(0.2 if j['env']=='pusht' else 0.)
                assert 'goal_action' in s['input'] and int(s['input']['goal_embed_0_level'])==2
        size=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
        if j['arm']!='B':newbytes+=size;durations.append(r['elapsed'])
        if j.get('load_gate'):load_keys.append(k)
        checks.append(dict(key=k,baseline_exact=r['baseline_exact'],side_calls=len(side),seconds=r['elapsed'],bytes=size,peak_memory=r['peak_memory_bytes']))
    assert steps<=6000 and all(n>0 for n in triggered.values()) and len(triggered)==12,'no legal intervention for configuration'
    hist=[json.loads(x) for x in (ROOT/'STATUS_HISTORY.jsonl').read_text().splitlines()]
    atload=[s for s in hist if s['phase']=='engineering' and len(s['active'])==16]
    assert atload and len(load_keys)==16,'16worker load not tested'
    assert all(any(read(ROOT/'progress'/f'{k}.json')['step']>=10 for _ in [0]) for k in load_keys)
    cfg=read(ROOT/'CONFIG.json');time_proxy=3*600*max(durations)/16;storage_proxy=1.5*newbytes/len(durations)*600
    passed=storage()+storage_proxy<cfg['storage_max_bytes'] and time_proxy<cfg['deadline_epoch']-time.time()
    v=dict(updated=now(),passed=passed,engineering_steps=steps,checks=checks,all12_method_configuration_interventions=True,all12_B_trajectories_match_E043=True,load_workers=16,peak_gpu_memory_mib=[max(s['peak_gpu_memory_mib'][g] for s in hist if 'peak_gpu_memory_mib' in s) for g in (0,1)],formal_time_proxy_seconds=time_proxy,formal_storage_proxy_bytes=storage_proxy,resource_limitations='task0/1 16worker engineering projection; x3 longest time and1.5 average storage; actual full task distribution may vary; hard caps retained')
    write(ROOT/'ENGINEERING_VALIDATION.json',v);(ROOT/'ENGINEERING_VALIDATION.md').write_text('# E045工程验收\n\n'+json.dumps(v,ensure_ascii=False,indent=2)+'\n');assert passed

def sync(message):
    docs=W/'runtime/repo/docs';note=now()+' E045：'+message
    for name in ('RESEARCH_STATE.md','RESEARCH_DECISIONS.md'):
        p=docs/name;s=p.read_text();i=s.index('\n')+1;p.write_text(s[:i]+'\n> '+note+' [查询](../../../runs/e045_shse_cross_environment_20261123_v1/QUERY_zh.md)。落盘快照。\n'+s[i:])
    for name in ('EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md'):
        with (docs/name).open('a') as f:f.write('\n### '+note+'\n\n冻结600新正式/300历史L3B复用及150历史L2参考，预算不自动扩大，无自动新实验/训练。\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['engineering','formal']);a=p.parse_args();lock=(ROOT/'CONTROLLER.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        verify()
        if a.phase=='formal':
            assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed'] and read(ROOT/'INDEPENDENT_REVIEW.json')['formal_allowed'];sync('工程/独立复核通过，每卡8总16worker启动600新回合；FourRoom/PushT L3冻结SHSE保持与刷新，两环境E043口径。')
        queue(a.phase)
        if a.phase=='engineering':validate()
        else:
            subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=True);sync('600/600新正式完成，结果已生成，科学复核待查询；未自动扩样/训练。')
        write(ROOT/f'{a.phase.upper()}_EXITED.json',dict(updated=now(),complete=True,automatic_next_stage=False))
    except BaseException as e:
        traceback.print_exc();write(ROOT/f'{a.phase.upper()}_EXITED.json',dict(updated=now(),complete=False,error=repr(e),automatic_next_stage=False))
        if a.phase=='formal':
            subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=False);sync('正式有限退出，查看完整与缺失，不自动重试/恢复。')
        raise
