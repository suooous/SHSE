"""Finite E043 gate runner and formal queue; never starts SHSE or retries jobs."""
import argparse,fcntl,json,os,shutil,signal,subprocess,sys,time,traceback
from io_utils import *
HANDLES=[]
def env_for(gpu):
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return e

def queue(keys,phase):
    jobs=read(ROOT/'JOBS.json');pending=list(keys);active={};done=[];failed=[];start=time.time();last_status=0
    assert not any((ROOT/'attempts'/k).exists() for k in keys),'existing attempt; no resume'
    def halt(*_):raise InterruptedError('controller signal')
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    try:
        while pending or active:
            cfg=read(ROOT/'CONFIG.json')
            if (ROOT/'STOP').exists():raise InterruptedError('STOP')
            if time.time()>cfg['deadline_epoch'] or (phase=='engineering' and time.time()>cfg['engineering_deadline_epoch']):raise InterruptedError('deadline')
            if shutil.disk_usage(ROOT).free<128*1024**3:raise InterruptedError('free disk reserve')
            if storage()>64*1024**3:raise InterruptedError('storage cap')
            for gpu in (0,1):
                capacity=(1 if phase=='engineering' else cfg['workers_per_gpu'])-sum(jobs[k]['gpu']==gpu for k in active)
                candidates=[k for k in pending if jobs[k]['gpu']==gpu][:capacity]
                for k in candidates:
                    pending.remove(k);p=ROOT/'logs'/f'{k}.log';p.parent.mkdir(exist_ok=True);f=p.open('w');HANDLES.append(f)
                    proc=subprocess.Popen([str(PYTHON),str(ROOT/'code/worker.py'),k],env=env_for(gpu),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    active[k]=(proc,time.time());write(ROOT/'launched'/f'{k}.json',dict(pid=proc.pid,epoch=time.time(),gpu=gpu,job=jobs[k]))
            for k,(p,st) in list(active.items()):
                rc=p.poll()
                if rc is not None:
                    active.pop(k);rec=ROOT/'receipts'/f'{k}.json';r=read(rec) if rec.exists() else None
                    expected_stop=bool(jobs[k].get('stop_at'))
                    passed=bool(r and ((rc==0 and r['complete']) or (expected_stop and rc==2 and not r['complete'] and r['steps']==10 and 'signal' in (r['error'] or ''))))
                    (done if passed else failed).append(k)
                else:
                    progress=ROOT/'progress'/f'{k}.json';last=read(progress)['epoch'] if progress.exists() else st
                    if time.time()-st>4*3600 or time.time()-last>1800:raise InterruptedError(f'worker timeout {k}')
            if failed:raise RuntimeError(f'failed jobs {failed}')
            if time.time()-last_status>=10 or not active:
                status=dict(updated=now(),phase=phase,active={k:dict(pid=p.pid,gpu=jobs[k]['gpu']) for k,(p,_) in active.items()},done=len(done),total=len(keys),pending=len(pending),failed=failed,elapsed=time.time()-start)
                write(ROOT/'STATUS.json',status)
                with (ROOT/'STATUS_HISTORY.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
                last_status=time.time()
            time.sleep(.5)
    finally:
        for k,(p,_) in active.items():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for k,(p,_) in active.items():
            try:p.wait(timeout=40)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for f in HANDLES:f.close()
    return done

def engineering():
    import numpy as np
    cfg=read(ROOT/'CONFIG.json')
    keys=[k for k,j in read(ROOT/'JOBS.json').items() if j['phase']=='engineering']
    queue(keys,'engineering');checks=[]
    for group in ('fourroom_l3','pusht_l3','pusht_l2'):
        off=f'ENG_{group}_s42_t00_OFF_V13';on=f'ENG_{group}_s42_t00_ON_V13'
        a=load(ROOT/'attempts'/off/'trajectory.pt');b=load(ROOT/'attempts'/on/'trajectory.pt')
        for field in ('states','actions','flags','input_hashes'):assert digest(a[field])==digest(b[field]),('logger changed trajectory',group,field)
        rr=read(ROOT/'receipts'/f'{on}.json');assert rr['complete'];assert len(b['solves'])>0
        records=load(next((ROOT/'attempts'/on/'solves').glob('*.pt')))
        assert records['initial'].shape==records['final'].shape
        assert len(records['grad_norms'])==len(records['costs'])
        assert all(np.isfinite(x) for x in records['grad_norms'])
        checks.append(dict(group=group,full_input_action_state_flags_exact=True,steps=rr['steps'],n_solves=len(b['solves']),peak_memory=rr['peak_memory_bytes'],on_seconds=rr['elapsed'],off_seconds=read(ROOT/'receipts'/f'{off}.json')['elapsed']))
    step_total=sum(read(ROOT/'receipts'/f'{k}.json')['steps'] for k in keys)
    assert step_total<=3000
    passed=dict(updated=now(),passed=True,checks=checks,steps=step_total,stop_gate='signal after exactly 10 physical steps; partial record saved',cpu_validation=read(ROOT/'CPU_VALIDATION.json'))
    write(ROOT/'ENGINEERING_VALIDATION.json',passed)
    (ROOT/'ENGINEERING_VALIDATION.md').write_text('# E043工程验收\n\n'+json.dumps(passed,ensure_ascii=False,indent=2)+'\n\n所有日志开关比较为独立进程同卡、相同环境/规划种子完整210/90步；完整逐步输入hash含pixels与动作/物理诊断状态/flags相同。合法inactive NaN按一致字节保留。未证明中途Pymunk接触缓存可恢复，不使用中途反事实。\n')
    return passed

def formal():
    verify();assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed']
    assert read(ROOT/'INDEPENDENT_REVIEW.json')['formal_allowed']
    keys=[k for k,j in read(ROOT/'JOBS.json').items() if j['phase']=='formal']
    done=queue(keys,'formal');assert len(done)==450
    subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=True)
    write(ROOT/'FORMAL_EXITED.json',dict(updated=now(),complete=True,formal_episodes=450,automatic_next_stage=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['engineering','formal']);a=p.parse_args()
    lock=(ROOT/'CONTROLLER.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if a.phase=='engineering':engineering()
        else:formal()
    except BaseException as e:
        traceback.print_exc();write(ROOT/f'{a.phase.upper()}_EXITED.json',dict(updated=now(),complete=False,error=repr(e),automatic_next_stage=False))
        if a.phase=='formal':subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=False)
        raise
