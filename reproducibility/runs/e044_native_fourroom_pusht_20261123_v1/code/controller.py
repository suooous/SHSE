import argparse,fcntl,os,signal,subprocess,time,shutil,json,traceback
from io_utils import *

def environment(gpu):
    e=os.environ.copy()
    for k in ('CUBLAS_WORKSPACE_CONFIG','PYTHONHASHSEED','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        e.pop(k,None)
    e.update(CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return e

def records(message):
    docs=W/'runtime/repo/docs';note=now()+' E044：'+message
    for name in ('RESEARCH_STATE.md','RESEARCH_DECISIONS.md'):
        p=docs/name;s=p.read_text();i=s.index('\n')+1;p.write_text(s[:i]+'\n> '+note+' [查询](../../../runs/e044_native_fourroom_pusht_20261123_v1/QUERY_zh.md)。落盘快照。\n'+s[i:])
    for name in ('EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md'):
        with (docs/name).open('a') as f:f.write('\n### '+note+'\n\n冻结450正式、无自动重试/训练/SHSE，实际原生随机环境及版本边界保留。\n')

def queue(phase):
    cfg=read(ROOT/'CONFIG.json');jobs=read(ROOT/'JOBS.json');pending=[k for k,j in jobs.items() if j['phase']==phase];active={};finished=[];failed=[];last=0;handles=[]
    assert not any((ROOT/'attempts'/k).exists() for k in pending),'no overwrite/resume'
    def halt(*_):raise InterruptedError('controller signal')
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    try:
        while pending or active:
            if (ROOT/'STOP').exists() or time.time()>cfg['deadline_epoch']:raise InterruptedError('STOP/deadline')
            if phase=='engineering' and time.time()>cfg['engineering_deadline_epoch']:raise InterruptedError('engineering deadline')
            if shutil.disk_usage(ROOT).free<cfg['free_reserve_bytes'] or storage()>cfg['storage_max_bytes']:raise InterruptedError('storage cap/free reserve')
            for gpu in (0,1):
                cap=(1 if phase=='engineering' else 4)-sum(jobs[k]['gpu']==gpu for k in active)
                for k in [k for k in pending if jobs[k]['gpu']==gpu][:cap]:
                    pending.remove(k);(ROOT/'logs').mkdir(exist_ok=True);f=(ROOT/'logs'/f'{k}.log').open('w');handles.append(f)
                    p=subprocess.Popen([str(PYTHON),str(ROOT/'code/native_worker.py'),k],env=environment(gpu),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    active[k]=(p,time.time());write(ROOT/'launched'/f'{k}.json',dict(updated=now(),pid=p.pid,job=jobs[k]))
            for k,(p,started) in list(active.items()):
                rc=p.poll()
                if rc is not None:
                    del active[k];path=ROOT/'job_receipts'/f'{k}.json';r=read(path) if path.exists() else None
                    stop=jobs[k].get('stop_at')
                    valid=bool(r and ((rc==0 and r['complete'] and r['completed_tasks']==jobs[k]['planned_tasks']) or (stop and rc==2 and not r['complete'] and (ROOT/'receipts'/f'{k}_t00.json').exists() and read(ROOT/'receipts'/f'{k}_t00.json')['steps']==10)))
                    (finished if valid else failed).append(k)
                else:
                    path=ROOT/'progress'/f'{k}.json';heart=read(path)['epoch'] if path.exists() else started
                    if time.time()-started>12*3600 or time.time()-heart>1800:raise InterruptedError('worker timeout '+k)
            if failed:raise RuntimeError('job failure '+str(failed))
            if time.time()-last>15 or not active:
                receipts=[read(p) for p in (ROOT/'receipts').glob('*.json')] if (ROOT/'receipts').exists() else []
                status=dict(updated=now(),phase=phase,active={k:dict(pid=p.pid,gpu=jobs[k]['gpu']) for k,(p,t) in active.items()},done=sum(r['complete'] and r['job']['phase']==phase for r in receipts),total=450 if phase=='formal' else 3,pending_jobs=len(pending),finished_jobs=finished,failed=failed)
                write(ROOT/'STATUS.json',status)
                with (ROOT/'STATUS_HISTORY.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
                last=time.time()
            time.sleep(1)
    finally:
        for p,t in active.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p,t in active.values():
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for f in handles:f.close()

def engineering_check():
    import numpy as np
    from omegaconf import OmegaConf
    checks=[]
    for g in ('fourroom_l3','pusht_l3','pusht_l2'):
        key=f'ENG_{g}_s42_V11';r=read(ROOT/'receipts'/f'{key}_t00.json');p=ROOT/'attempts'/key/'tasks/00'
        tr=load(p/'trajectory.pt');identity=load(p/'identity.pt');reset=load(p/'reset.pt');initial=load(p/'initial.pt')
        native=OmegaConf.to_container(OmegaConf.load(ROOT/'attempts'/key/'native/metrics.yaml'),resolve=True)
        assert r['complete'] and len(tr['actions'])==r['steps'] and len(tr['flags'])==r['steps'] and len(tr['states'])==r['steps']+1
        assert bool(native['episode_successes'][0])==r['success']==bool(any(x[0] for x in tr['flags']))
        assert reset['supplied_seed'] is None and 'seed' not in identity['source_task']
        assert len(tr['solve_keys'])>0
        for f in (p/'solves').glob('*.pt'):
            v=load(f);assert len(v['costs'])==len(v['grad_norms']) and len(v['costs'])>0
            assert np.isfinite(v['grad_norms']).all() and v['initial'].shape==v['final'].shape
        settings=read(ROOT/'attempts'/key/'RUNTIME_SETTINGS.json');assert settings['deterministic'] is False and all(x is None for x in settings['extra_environment'].values())
        checks.append(dict(group=g,steps=r['steps'],seconds=read(ROOT/'job_receipts'/f'{key}.json')['elapsed'],bytes=sum(f.stat().st_size for f in (ROOT/'attempts'/key).rglob('*') if f.is_file()),peak_memory=r['peak_memory_bytes'],reset_none=True,native_metrics_trace_consistent=True,runtime=settings))
    stop=read(ROOT/'receipts/ENG_STOP_pusht_l3_V11_t00.json');assert not stop['complete'] and stop['steps']==10 and stop['error']
    step_total=sum(read(p)['steps'] for p in (ROOT/'receipts').glob('ENG_*.json'));assert step_total<=2000
    cfg=read(ROOT/'CONFIG.json');time_proxy=max(2*150*sum(v['seconds'] for v in checks)/8, 2*2*50*max(v['seconds'] for v in checks));bytes_proxy=1.5*150*sum(v['bytes'] for v in checks)
    passed=time_proxy<cfg['deadline_epoch']-time.time() and storage()+bytes_proxy<cfg['storage_max_bytes'] and 4*max(v['peak_memory'] for v in checks)<24*1024**3
    v=dict(updated=now(),passed=passed,checks=checks,engineering_steps=step_total,formal_time_proxy_seconds=time_proxy,formal_storage_proxy_bytes=bytes_proxy,limits='single-task engineering proxies; remaining hard caps apply; no author-run equivalence claim')
    write(ROOT/'ENGINEERING_VALIDATION.json',v);(ROOT/'ENGINEERING_VALIDATION.md').write_text('# E044原生工程验收\n\n'+json.dumps(v,ensure_ascii=False,indent=2)+'\n')
    assert passed;return v

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['engineering','formal']);a=parser.parse_args();lock=(ROOT/'CONTROLLER.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        verify()
        if a.phase=='formal':
            assert read(ROOT/'ENGINEERING_VALIDATION.json')['passed'] and read(ROOT/'INDEPENDENT_REVIEW.json')['formal_allowed'];records('双卡总8worker正式启动，三配置九模型原生job，450回合；工程通过，无自动下一阶段。')
        queue(a.phase)
        if a.phase=='engineering':engineering_check()
        else:
            subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=True);records('450/450正式结束，结果已生成，等待科学复核；无自动SHSE。')
        write(ROOT/f'{a.phase.upper()}_EXITED.json',dict(updated=now(),complete=True,automatic_next_stage=False))
    except BaseException as e:
        traceback.print_exc();write(ROOT/f'{a.phase.upper()}_EXITED.json',dict(updated=now(),complete=False,error=repr(e),automatic_next_stage=False))
        if a.phase=='formal':
            subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=False);records('正式有限退出，查看完整/部分回执与退出原因，不自动重试。')
        raise
