"""Finite frozen experiment queue. No retry, overwrite or scientific adaptation."""
import argparse,fcntl,json,os,shutil,signal,subprocess,time,traceback
from pathlib import Path
from io_utils import ROOT,W,PYTHON,read,write,sha,verify,storage,now
NL=chr(10)

def phase_seconds(config,phase):
    return float(config.get(phase+'_seconds',config.get(phase+'_time_budget_seconds',10800 if phase=='engineering' else 86400)))

def gate(phase):
    name='DESIGN_ACCEPTANCE.json' if phase=='engineering' else 'GATE2_ACCEPTANCE.json'
    value=read(ROOT/name);field='engineering_allowed' if phase=='engineering' else 'formal_allowed'
    assert value.get(field) is True,('independent gate refused',name)
    for field,file in [('code_manifest_sha','CODE_MANIFEST.json'),('protocol_manifest_sha','PROTOCOL_MANIFEST.json'),('jobs_sha','JOBS.json')]:
        assert value[field]==sha(ROOT/file),('stale gate',name,field)
    if phase=='formal':
        engineering=read(ROOT/'ENGINEERING_VALIDATION.json')
        assert engineering.get('passed') is True
        assert read(ROOT/'ENGINEERING_EXITED.json').get('complete') is True
        assert value['engineering_validation_sha']==sha(ROOT/'ENGINEERING_VALIDATION.json'),'stale engineering gate'
    return value

def sync(message,phase):
    docs=W/'runtime/repo/docs';experiment=read(ROOT/'CONFIG.json')['experiment'];note=now()+' '+experiment+'：'+message
    link='[查询](../../../runs/'+ROOT.name+'/QUERY_zh.md)'
    with (docs/'.EXPERIMENT_LOG.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in ['RESEARCH_STATE.md','RESEARCH_DECISIONS.md','EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md']:
            p=docs/name;text=p.read_text();i=text.index(NL)+1
            p.write_text(text[:i]+NL+'> '+note+' '+link+'。有限执行落盘快照，非持续助手监控。'+NL+text[i:])
        for name in ['EXPERIMENT_LOG.md','RESEARCH_DECISIONS.md']:
            with (docs/name).open('a') as f:f.write(NL*2+'### '+note+NL*2+'固定官方50任务×3checkpoint×3臂，阶段'+phase+'；不按收益调整方法或队列，无训练/扩样/自动重试。'+NL)

def env_for(gpu):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env

def sequence_stop():
    value=os.environ.get('EXPERIMENT_SEQUENCE_STOP')
    return bool(value and Path(value).exists())

def queue(phase):
    config=read(ROOT/'CONFIG.json');jobs=read(ROOT/'JOBS.json');arms=config['arms']
    pending=[key for key,job in jobs.items() if job['phase']==phase]
    pending.sort(key=lambda key:(not jobs[key].get('load_gate',False),jobs[key].get('task',0),jobs[key].get('seed',0),arms.index(jobs[key]['arm'])))
    assert pending,'empty phase'
    assert all(not (ROOT/'attempts'/key).exists() and not (ROOT/'receipts'/f'{key}.json').exists() for key in pending),'no overwrite/retry/resume'
    assert all(jobs[key]['gpu'] in [0,1] for key in pending)
    phase_start=time.time();deadline=phase_start+phase_seconds(config,phase)
    timing=dict(updated=now(),phase=phase,start_epoch=phase_start,phase_start_epoch=phase_start,deadline_epoch=deadline,engineering_deadline_epoch=deadline if phase=='engineering' else None)
    write(ROOT/'RUN_TIMING.json',timing)
    with (ROOT/'RUN_TIMING_HISTORY.jsonl').open('a') as f:f.write(json.dumps(timing)+NL)
    active={};finished=[];failed=[];handles={};peak=[0,0];last=0.;reason=None;total=len(pending);first_formal_workers={};startup_written=False
    def halted(*args):raise InterruptedError('controller signal')
    signal.signal(signal.SIGTERM,halted);signal.signal(signal.SIGINT,halted)
    def budget_state():
        receipt_paths=list((ROOT/'receipts').glob('*.json'));receipts={p.stem:read(p) for p in receipt_paths}
        accounted=sum(int(r['steps'])+int(r.get('initialization_steps',5)) for r in receipts.values())
        engineering=sum(int(r['steps']) for r in receipts.values() if r['job']['phase']=='engineering')
        inflight=0;reserved=0;eng_reserved=0
        for key in active:
            if key in receipts:continue
            path=ROOT/'progress'/f'{key}.json';step=int(read(path).get('step',0)) if path.exists() else 0
            inflight+=step+5
            maxsteps=int(jobs[key].get('stop_at',jobs[key].get('limit',350)))
            reserved+=maxsteps+5
            if jobs[key]['phase']=='engineering':eng_reserved+=maxsteps
        return accounted,engineering,inflight,reserved,eng_reserved
    try:
        while pending or active:
            if (ROOT/'STOP').exists() or sequence_stop():raise InterruptedError('STOP')
            if time.time()>deadline:raise InterruptedError(phase+' deadline')
            if shutil.disk_usage(ROOT).free<int(config['free_reserve_bytes']) or storage()>int(config['storage_max_bytes']):raise InterruptedError('storage/free reserve cap')
            accounted,eng,inflight,reserved,eng_reserved=budget_state()
            if accounted+inflight>int(config['total_max_steps']):raise InterruptedError('total physical cap')
            for gpu in [0,1]:
                slots=int(config.get('workers_per_gpu',8))-sum(jobs[key]['gpu']==gpu for key in active)
                for key in [key for key in pending if jobs[key]['gpu']==gpu][:slots]:
                    maxsteps=int(jobs[key].get('stop_at',jobs[key].get('limit',350)))
                    if accounted+reserved+maxsteps+5>int(config['total_max_steps']):raise InterruptedError('cannot reserve complete job within total physical cap')
                    if phase=='engineering' and eng+eng_reserved+maxsteps>int(config['engineering_max_steps']):raise InterruptedError('cannot reserve engineering control budget')
                    pending.remove(key);(ROOT/'logs').mkdir(exist_ok=True);handle=(ROOT/'logs'/f'{key}.log').open('x');handles[key]=handle
                    process=subprocess.Popen([str(PYTHON),str(ROOT/'code/worker.py'),key],stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,env=env_for(gpu),start_new_session=True)
                    active[key]=(process,time.time());reserved+=maxsteps+5
                    if phase=='formal' and len(first_formal_workers)<16:
                        first_formal_workers[key]=dict(pid=process.pid,gpu=gpu)
                    if phase=='engineering':eng_reserved+=maxsteps
                    write(ROOT/'launched'/f'{key}.json',dict(updated=now(),pid=process.pid,job=jobs[key]))
            for key,(process,started) in list(active.items()):
                rc=process.poll()
                if rc is not None:
                    path=ROOT/'receipts'/f'{key}.json';receipt=read(path) if path.exists() else None;job=jobs[key]
                    valid=bool(receipt and receipt.get('job')==job and ((rc==0 and receipt.get('complete') is True and receipt.get('error') is None) or (job.get('expected_stop') and rc==2 and receipt.get('complete') is False and receipt.get('steps')==job['stop_at'])))
                    (finished if valid else failed).append(key);del active[key];handles[key].close()
                else:
                    path=ROOT/'progress'/f'{key}.json';heartbeat=read(path).get('epoch',started) if path.exists() else started
                    if time.time()-started>float(config['max_worker_seconds']) or time.time()-heartbeat>float(config['heartbeat_timeout_seconds']):raise InterruptedError('worker timeout '+key)
            if failed:raise RuntimeError('failed jobs, no retry: '+repr(failed))
            if phase=='formal' and not startup_written and len(first_formal_workers)==16:
                startup_rows=[]
                for first_key,identity in first_formal_workers.items():
                    progress_path=ROOT/'progress'/f'{first_key}.json'
                    progress=read(progress_path) if progress_path.exists() else {}
                    if progress.get('pid')==identity['pid'] and int(progress.get('step',0))>0:
                        startup_rows.append(dict(key=first_key,pid=identity['pid'],gpu=identity['gpu'],step=int(progress['step']),status=progress.get('status'),progress_saved_at=progress.get('updated')))
                if len(startup_rows)==16:
                    distribution={str(g):sum(row['gpu']==g for row in startup_rows) for g in [0,1]}
                    assert distribution=={'0':8,'1':8},'first formal16 distribution'
                    write(ROOT/'STARTUP_ACCEPTANCE.json',dict(updated=now(),passed=True,scope='one bounded first16 formal startup acceptance; later status loop only frozen guard/accounting',workers=startup_rows,per_gpu=distribution,gpu_identity_source='frozen job gpu assignment plus controller launch identity; GPU resource snapshot is STATUS.json',code_manifest_sha=sha(ROOT/'CODE_MANIFEST.json'),protocol_manifest_sha=sha(ROOT/'PROTOCOL_MANIFEST.json'),automatic_next_stage=False))
                    startup_written=True

            if phase=='formal' and not startup_written and time.time()-phase_start>float(config.get('startup_acceptance_seconds',900)):
                raise InterruptedError('bounded first16 formal startup acceptance expired')
            if time.time()-last>=30 or not active:
                query=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=15,check=True)
                gpuvalues=[[int(v.strip()) for v in line.split(',')] for line in query.stdout.strip().splitlines()];assert len(gpuvalues)==2
                for g,value in enumerate(gpuvalues):peak[g]=max(peak[g],value[0])
                if any(value[0]>int(config.get('gpu_memory_cap_mib',28672)) for value in gpuvalues):raise InterruptedError('GPU memory cap')
                accounted,eng,inflight,reserved,eng_reserved=budget_state()
                status=dict(updated=now(),experiment=config['experiment'],phase=phase,active={key:dict(pid=p.pid,gpu=jobs[key]['gpu']) for key,(p,t) in active.items()},done=len(finished),total=total,pending=len(pending),failed=failed,physical_steps_accounted=accounted+inflight,phase_started_at_epoch=phase_start,phase_deadline_epoch=deadline,gpu_memory_mib_utilization=gpuvalues,peak_gpu_memory_mib=peak)
                write(ROOT/'STATUS.json',status)
                with (ROOT/'STATUS_HISTORY.jsonl').open('a') as f:f.write(json.dumps(status)+NL)
                last=time.time()
            time.sleep(1)
    except BaseException as exc:
        reason=repr(exc);raise
    finally:
        for process,started in active.values():
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for process,started in active.values():
            try:process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()
        for handle in handles.values():handle.close()
        accounted,eng,inflight,reserved,eng_reserved=budget_state()
        status=dict(updated=now(),experiment=config['experiment'],phase=phase+'_stopped' if reason else phase+'_complete',active={},done=len(finished),total=total,pending=total-len(finished),failed=failed,physical_steps_accounted=accounted,reason=reason,automatic_retry=False,automatic_next_stage=False)
        write(ROOT/'STATUS.json',status)
        with (ROOT/'STATUS_HISTORY.jsonl').open('a') as f:f.write(json.dumps(status)+NL)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['engineering','formal']);args=parser.parse_args()
    lock=(ROOT/'CONTROLLER.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify();gate(args.phase)
    try:
        sync('开始'+args.phase+'固定队列，每卡最多8worker。',args.phase);queue(args.phase)
        if args.phase=='formal':
            subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=True)
            result=read(ROOT/'RESULTS.json');assert result['complete'] is True and result['completed']==450,'formal evidence incomplete'
            sync('450/450完整，结果及原定统计已生成，科学复核待查询；未自动训练或扩样。',args.phase)
        write(ROOT/(args.phase.upper()+'_EXITED.json'),dict(updated=now(),complete=True,phase=args.phase,automatic_retry=False,automatic_next_stage=False))
    except BaseException as exc:
        traceback.print_exc();write(ROOT/(args.phase.upper()+'_EXITED.json'),dict(updated=now(),complete=False,error=repr(exc),phase=args.phase,automatic_retry=False,automatic_next_stage=False))
        if args.phase=='formal':subprocess.run([str(PYTHON),str(ROOT/'code/report.py')],check=False)
        sync(args.phase+'有限退出，保存完整与异常，不自动重试。',args.phase);raise

if __name__=='__main__':main()
